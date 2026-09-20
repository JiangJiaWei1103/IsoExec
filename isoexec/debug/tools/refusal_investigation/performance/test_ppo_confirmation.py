"""Small CPU fixtures only; never import model frameworks or inspect GPU state."""

import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# The standalone tools run against older source snapshots, so their sibling
# imports deliberately do not depend on the selected IsoExec package layout.
sys.path.insert(0, str(Path(__file__).parent))
try:
    import ppo_common as common
    from ppo_confirmation_probe import native_counters
    from run_ppo_confirmation import cudnn_preflight
finally:
    sys.path.pop(0)


class PPOFixtureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir="/mnt/local_store")
        self.path = Path(self.temporary.name) / "requests.jsonl"

    def tearDown(self):
        self.temporary.cleanup()

    def test_adam_counter_coverage_and_native_state_identity(self):
        parameter, master = object(), object()
        sub = SimpleNamespace(param_groups=[{"params": [master]}], state={})
        hdo = SimpleNamespace(param_groups=[{"params": [parameter]}], state={},
            gpu_params_map_cpu_copy={parameter: master}, cpu_copys_map_gpu_param={master: parameter},
            cpu_optimizers=[sub])
        wrapper = SimpleNamespace(optimizer=hdo)
        self.assertEqual(list(native_counters(wrapper).values()), [0])
        with self.assertRaisesRegex(ValueError, "missing"):
            native_counters(wrapper, initialized=True)
        state = {"step": 1}
        hdo.state[parameter] = sub.state[master] = state
        self.assertEqual(list(native_counters(wrapper, initialized=True).values()), [1])
        sub.state[master] = dict(state)
        with self.assertRaisesRegex(ValueError, "alias"):
            native_counters(wrapper, initialized=True)
        sub.state[master] = state
        hdo.param_groups[0]["params"].append(object())
        with self.assertRaisesRegex(ValueError, "incomplete"):
            native_counters(wrapper, initialized=True)

    def test_standalone_cli_imports_without_test_path_leakage(self):
        root = Path(__file__).resolve().parent
        env = {**os.environ, "PYTHONPATH": "/unrelated-source-only-path", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
        for script in ("ppo_confirmation_probe.py", "run_ppo_confirmation.py", "prepare_ppo_confirmation.py"):
            result = subprocess.run([sys.executable, "-B", str(root / script), "--help"],
                                    env=env, cwd=self.temporary.name, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("usage:", result.stdout)

    def test_runtime_preflight_is_cpu_only_and_fails_closed(self):
        fake = SimpleNamespace(returncode=0, stdout='{"cudnn_version":92301,"cuda_initialized":false}', stderr="")
        with patch("run_ppo_confirmation.subprocess.run", return_value=fake) as run:
            receipt = cudnn_preflight({"CUDA_VISIBLE_DEVICES": "0,1", "LD_LIBRARY_PATH": "/pinned"})
        self.assertEqual(receipt["cudnn_version"], 92301)
        self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(run.call_args.kwargs["env"]["LD_LIBRARY_PATH"], "/pinned")
        self.assertIn("torch.cuda.is_initialized()", run.call_args.args[0][-1])
        fake.returncode, fake.stderr = 1, "incompatible cuDNN"
        with patch("run_ppo_confirmation.subprocess.run", return_value=fake), self.assertRaisesRegex(RuntimeError, "incompatible"):
            cudnn_preflight({})

    def records(self):
        return [{"request_id": f"request-{group}-{repeat}", "session_id": f"instance-{group}_{repeat}",
                 "prompt_token_ids": [1], "output_token_ids": [2] * (10 + group * 100)}
                for group in range(4) for repeat in range(16)]

    def save(self, rows):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def test_selection_scans_full_batch_and_keeps_complete_groups(self):
        self.save(self.records())
        selected, note = common.select_requests(self.path, seed=0, samples=32)
        self.assertEqual(len(selected), 32)
        self.assertEqual(note["all_lengths"]["count"], 64)
        self.assertEqual(note["complete_prompt_groups"], 4)
        self.assertTrue(any(row["session_id"].startswith("instance-3_") for row in selected))
        self.assertEqual(selected, common.select_requests(self.path, seed=0, samples=32)[0])
        for start in (0, 16):
            self.assertEqual([int(row["session_id"].rsplit("_", 1)[1]) for row in selected[start:start + 16]], list(range(16)))

    def test_selection_is_not_completion_order_dependent(self):
        rows = self.records()
        self.save(rows)
        first, _ = common.select_requests(self.path, seed=0, samples=32)
        self.save(list(reversed(rows)))
        second, _ = common.select_requests(self.path, seed=0, samples=32)
        self.assertEqual([row["request_id"] for row in first], [row["request_id"] for row in second])

    def test_duplicate_and_multiturn_identity_refuse(self):
        rows = self.records()
        self.save(rows + [rows[0]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            common.select_requests(self.path, seed=0, samples=32)
        extra = dict(rows[0], request_id="second-turn")
        self.save(rows + [extra])
        with self.assertRaisesRegex(ValueError, "multi-turn"):
            common.select_requests(self.path, seed=0, samples=32)

    def test_partial_input_and_missing_groups_refuse(self):
        self.save(self.records()[:15])
        with self.assertRaisesRegex(ValueError, "insufficient"):
            common.select_requests(self.path, seed=0, samples=16)
        self.save(self.records())
        self.path.write_text(self.path.read_text().rstrip("\n"))
        with self.assertRaisesRegex(ValueError, "partial"):
            common.select_requests(self.path, seed=0, samples=32)

    def test_historical_worker_delta_must_be_exact(self):
        original = "def method():\n        pass\n"
        changed = original + common.ADDED_BEFORE + common.ADDED_AFTER
        expected = hashlib.sha256(original.encode()).hexdigest()
        self.assertEqual(common.restore_worker(changed, expected), original.encode())
        with self.assertRaisesRegex(ValueError, "receipt"):
            common.restore_worker(changed, "0" * 64)
        with self.assertRaisesRegex(ValueError, "two reviewed"):
            common.restore_worker(changed + common.ADDED_AFTER, expected)

    def test_probe_uses_native_worker_and_no_ray_lifecycle_or_copied_loss(self):
        path = Path(__file__).with_name("ppo_confirmation_probe.py")
        tree = ast.parse(path.read_text())
        calls = {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
        for required in ("worker.init_worker_process_group", "worker.init_model", "worker.forward_backward", "worker.optim_step"):
            self.assertIn(required, calls)
        for forbidden in ("ray.init", "ray.shutdown", "loss.backward", "optimizer.step"):
            self.assertNotIn(forbidden, calls)
        text = path.read_text()
        self.assertLess(text.index('os.environ["LOCAL_RANK"] = str(local_rank)'), text.index('worker.init_worker_process_group()'))
        self.assertIn('"SKYRL_DUMP_INFRA_LOG_TO_STDOUT"', Path(__file__).with_name("run_ppo_confirmation.py").read_text())


if __name__ == "__main__":
    unittest.main()
