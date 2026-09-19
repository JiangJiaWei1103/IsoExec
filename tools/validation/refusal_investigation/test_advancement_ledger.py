"""CPU-only retention and completion checks for the standalone ledger."""

import argparse
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("advancement_ledger", Path(__file__).with_name("advancement_ledger.py"))
ledger = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ledger)


class AdvancementLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.run = self.base / "run"
        self.run.mkdir()
        self.root = self.base / "artifacts"
        self.receipt = self.root / ".trainer/rank0-pid123/update1/after-step.json"
        self.receipt.parent.mkdir(parents=True)
        self.value = {
            "rank": 0,
            "update": 1,
            "phase": "after-step",
            "version": "weight-version-1",
            "verdict": "clean",
            "layout": {
                "parameter": {
                    "status": "owned",
                    "update_status": "advanced",
                    "state_values": {"step": 1},
                    "state_keys": ["step"],
                }
            },
            "hashes": {"parameter/cpu-input-gradient/tile0": "saved-fingerprint"},
            "failures": [],
            "nonfinite": {},
        }
        self.write_receipt()
        self.write_norm("3.2")
        self.args = argparse.Namespace(
            output=self.base / "ledger.json",
            artifact_root=self.root,
            run=self.run,
            ranks=1,
            updates=1,
            steps=1,
        )

    def write_receipt(self, value=None):
        self.receipt.write_text(json.dumps(self.value if value is None else value))

    def write_norm(self, value):
        (self.run / "run.log").write_text(
            "2026-09-19 01:00:00.000 | INFO | skyrl.train.trainer:train:346 - Finished: 'step', time cost: 1.0s\n"
            "2026-09-19 01:00:00.001 | INFO | skyrl.train.trainer:train:524 - Step 1:\n"
            f" 'policy/grad_norm': '{value}',\n"
            "Training Batches Processed: 100%|xx| 1/1 [00:01<00:00, 1s/it]\n"
        )

    def test_clean_cached_receipt_and_rotation(self):
        result = ledger.poll(self.args)
        self.assertTrue(result["evidence_complete"])
        read_text = Path.read_text

        def refuse_receipt_read(path, *args, **kwargs):
            if path.resolve() == self.receipt.resolve():
                raise AssertionError("unchanged receipt should use cache")
            return read_text(path, *args, **kwargs)

        with patch.object(Path, "read_text", refuse_receipt_read):
            self.assertTrue(ledger.poll(self.args)["evidence_complete"])
        self.receipt.unlink()
        self.assertTrue(ledger.poll(self.args)["evidence_complete"])

    def test_skip_remains_anomaly_after_rewrite(self):
        value = copy.deepcopy(self.value)
        value["layout"]["parameter"]["update_status"] = "not-advanced"
        self.write_receipt(value)
        self.assertFalse(ledger.poll(self.args)["advancement_complete"])
        self.write_receipt()
        result = ledger.poll(self.args)
        self.assertFalse(result["advancement_complete"])
        self.assertTrue(next(iter(result["files"].values()))["observed_violation"])

    def test_missing_cpu_evidence_and_nonfinite_counter(self):
        for field in ("update_status", "state_keys"):
            with self.subTest(field=field):
                value = copy.deepcopy(self.value)
                del value["layout"]["parameter"][field]
                self.assertGreater(ledger.summarize(value, 0, 1)["violation_count"], 0)
        value = copy.deepcopy(self.value)
        value["hashes"] = {}
        self.assertGreater(ledger.summarize(value, 0, 1)["violation_count"], 0)
        value = copy.deepcopy(self.value)
        value["layout"]["parameter"]["state_values"]["step"] = float("nan")
        self.assertGreater(ledger.summarize(value, 0, 1)["violation_count"], 0)
        value = copy.deepcopy(self.value)
        value["layout"]["parameter"]["status"] = "not-owned"
        result = ledger.summarize(value, 0, 1)
        self.assertEqual(result["owned"], 0)
        self.assertGreater(result["violation_count"], 0)

    def test_partial_and_unstable_reads_retry(self):
        self.receipt.write_text("{")
        self.assertTrue(ledger.poll(self.args)["pending"])
        self.write_receipt()
        read_text = Path.read_text

        def mutate_after_read(path, *args, **kwargs):
            contents = read_text(path, *args, **kwargs)
            if path.resolve() == self.receipt.resolve():
                path.write_text(contents + "\n")
            return contents

        with patch.object(Path, "read_text", mutate_after_read):
            result = ledger.poll(self.args)
        self.assertTrue(result["pending"])
        self.assertFalse(result["files"])
        self.assertFalse(result["evidence_complete"])
        self.assertTrue(ledger.poll(self.args)["evidence_complete"])

    def test_identity_and_coverage_cannot_change(self):
        ledger.poll(self.args)
        for field, value in (
            ("ranks", 2),
            ("updates", 2),
            ("steps", 2),
            ("run", self.base / "other-run"),
            ("artifact_root", self.base / "other-artifacts"),
        ):
            with self.subTest(field=field):
                changed = copy.copy(self.args)
                setattr(changed, field, value)
                with self.assertRaises(ValueError):
                    ledger.poll(changed)

    def test_positive_arguments_and_final_norm(self):
        for value in ("0", "-1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                ledger.positive_int(value)
        for value in ("0", "-1", "nan", "inf"):
            with self.assertRaises(argparse.ArgumentTypeError):
                ledger.positive_interval(value)
        for field in ("ranks", "updates", "steps"):
            changed = copy.copy(self.args)
            setattr(changed, field, 0)
            with self.assertRaises(ValueError):
                ledger.poll(changed)
        self.write_norm("nan")
        result = ledger.poll(self.args)
        self.assertTrue(result["advancement_complete"])
        self.assertFalse(result["evidence_complete"])
        self.assertFalse(result["final_grad_norm"]["finite"])
        (self.run / "exit.json").write_text('{"exit_code": 1}')
        self.assertEqual(ledger.poll(self.args)["terminal"], {"exit_code": 1})


class CompletedNormTests(unittest.TestCase):
    @staticmethod
    def record(message, second=0, pid=123, function="train"):
        return (
            f"(skyrl_entrypoint pid={pid}) 2026-09-19 01:00:{second:02d}.000 | INFO | "
            f"skyrl.train.trainer:{function}:524 - {message}\n"
        )

    @staticmethod
    def progress(step, total=50):
        return f"Training Batches Processed: 2%|xx| {step}/{total} [00:01<00:02, 1s/it]\n"

    def event(self, step, value="0.15368119813501835", total=50):
        return (
            self.record("Finished: 'step', time cost: 2253.20s", step)
            + self.record("{'policy_entropy': 0.4, 'grad_norm': " + value + "}", step)
            + self.progress(step, total)
        )

    def test_current_log_format_two_completed_steps_and_refreshes(self):
        text = self.progress(0) + self.event(1) + self.progress(1) + self.event(2, "0.25")
        norms, errors, pending = ledger.completed_grad_norms(text, 50)
        self.assertFalse(errors)
        self.assertEqual(norms["1"]["value"], 0.15368119813501835)
        self.assertEqual(norms["2"]["value"], 0.25)
        self.assertTrue(all(row["valid"] for row in norms.values()))
        self.assertEqual(pending["last_completed_progress"], 2)

    def test_ansi_and_carriage_return_progress(self):
        text = self.event(1).replace("INFO", "\x1b[32mINFO\x1b[0m").replace("Training Batches", "\rTraining Batches")
        norms, errors, _ = ledger.completed_grad_norms(text, 50)
        self.assertFalse(errors)
        self.assertTrue(norms["1"]["valid"])

    def test_generated_response_text_and_untrusted_metrics_do_not_count(self):
        fake = (
            "Step 1:\n 'policy/grad_norm': 999,\n"
            "{'grad_norm': 999}\n" + self.record("{'grad_norm': 999}", function="log_train_results") + self.progress(1)
        )
        norms, errors, _ = ledger.completed_grad_norms(fake, 50)
        self.assertEqual(norms, {})
        self.assertFalse(errors)
        norms, errors, _ = ledger.completed_grad_norms(fake + self.event(1), 50)
        self.assertEqual(norms["1"]["value"], 0.15368119813501835)
        self.assertFalse(errors)

    def test_explicit_progress_prevents_ordinal_guessing(self):
        for step, total in ((3, 50), (1, 99)):
            with self.subTest(step=step, total=total):
                norms, errors, _ = ledger.completed_grad_norms(self.event(step, total=total), 50)
                self.assertFalse(norms)
                self.assertTrue(errors)

    def test_failed_step_cleanup_does_not_mean_completed(self):
        text = self.record("Finished: 'step', time cost: 2253.20s") + self.progress(0)
        norms, errors, pending = ledger.completed_grad_norms(text, 50)
        self.assertFalse(norms)
        self.assertFalse(errors)
        self.assertIsNotNone(pending["unassociated_finish"])
        norms, errors, _ = ledger.completed_grad_norms(self.record("{'grad_norm': 1}") + self.progress(1), 50)
        self.assertFalse(norms)
        self.assertTrue(errors)

    def test_partial_writes_never_create_premature_completion(self):
        text = self.event(1)
        for end in (text.index("\n"), text.index("grad_norm") + 15, len(text) - 1):
            with self.subTest(end=end):
                norms, _, pending = ledger.completed_grad_norms(text[:end], 50)
                self.assertFalse(norms)
                self.assertTrue(pending["partial_trailing_line"])
        self.assertTrue(ledger.completed_grad_norms(text, 50)[0]["1"]["valid"])

    def test_nonfinite_malformed_and_duplicate_norm_keys_refuse(self):
        for value in (
            "nan",
            "inf",
            "-inf",
            "'NaN'",
            "True",
            "None",
            "[]",
            "tensor(1)",
            "1, 'grad_norm': 2",
            "'broken",
        ):
            with self.subTest(value=value):
                norms, errors, _ = ledger.completed_grad_norms(self.event(1, value), 50)
                self.assertFalse(norms["1"]["finite"])
                self.assertFalse(norms["1"]["valid"])
                self.assertTrue(errors)

    def test_duplicate_metrics_or_completed_event_do_not_overwrite(self):
        lines = self.event(1).splitlines(keepends=True)
        norms, errors, _ = ledger.completed_grad_norms(lines[0] + lines[1] * 2 + lines[2], 50)
        self.assertFalse(norms["1"]["valid"])
        self.assertTrue(errors)
        norms, errors, _ = ledger.completed_grad_norms(lines[0] * 2 + lines[1] + lines[2], 50)
        self.assertFalse(norms["1"]["valid"])
        self.assertTrue(errors)
        norms, errors, _ = ledger.completed_grad_norms(self.event(1) + self.event(1, "999"), 50)
        self.assertEqual(norms["1"]["value"], 0.15368119813501835)
        self.assertFalse(norms["1"]["valid"])
        self.assertTrue(errors)

    def test_trainer_pid_change_is_not_associated(self):
        text = (
            self.record("Finished: 'step', time cost: 1.0s", pid=1)
            + self.record("{'grad_norm': 1}", pid=2)
            + self.progress(1)
        )
        norms, errors, _ = ledger.completed_grad_norms(text, 50)
        self.assertFalse(norms["1"]["valid"])
        self.assertTrue(errors)

    def test_progress_pid_and_metrics_timestamp_must_agree(self):
        valid = self.event(1)
        for text in (
            valid.replace("Training Batches", "(skyrl_entrypoint pid=999) Training Batches"),
            valid.replace(
                "01:00:01.000 | INFO | skyrl.train.trainer:train:524 - {",
                "01:00:00.000 | INFO | skyrl.train.trainer:train:524 - {",
            ),
        ):
            norms, errors, _ = ledger.completed_grad_norms(text, 50)
            self.assertFalse(norms["1"]["valid"])
            self.assertTrue(errors)
        compact = valid.replace("Training Batches Processed", "TrainingBatchesProcessed")
        self.assertTrue(ledger.completed_grad_norms(compact, 50)[0]["1"]["valid"])

    def test_trusted_legacy_header_must_match_progress(self):
        for declared in (1, 2):
            text = (
                self.record("Finished: 'step', time cost: 1.0s")
                + self.record(f"Step {declared}:")
                + " 'policy/grad_norm': '0.25',\n"
                + self.progress(1)
            )
            norms, errors, _ = ledger.completed_grad_norms(text, 50)
            self.assertEqual(norms["1"]["valid"], declared == 1)
            self.assertEqual(bool(errors), declared != 1)
            self.assertEqual(norms["1"]["format"], "legacy-policy")


if __name__ == "__main__":
    unittest.main()
