import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from isoexec.debug.tools.refusal_investigation import state_journal as module


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = self.base / "artifacts" / "run-one"
        self.run = self.base / "runs" / "run-one"
        self.output = self.base / "archive"
        self.root.mkdir(parents=True)
        self.run.mkdir(parents=True)
        self.opened = []

    def tearDown(self):
        for journal in self.opened:
            journal.close()
        self.temp.cleanup()

    def journal(self, **kwargs):
        result = module.Journal(self.root, self.run, self.output, **kwargs)
        self.opened.append(result)
        return result

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return path

    def update(self, *, rank=0, update=1, phase="after-step", value=1):
        return self.write(f".trainer/rank{rank}-pid100/update{update}/{phase}.json", {
            "rank": rank, "update": update, "phase": phase, "version": "runid:0001",
            "hashes": {"tensor/model/tile0": [value]}, "layout": {"tensor": {"start": 0, "end": 4}}, "verdict": "clean",
        })

    def trace(self, step=1, closed=False):
        path = self.root / f".engine/step{step}/rank0-pid200/trace.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'{"scheduler_step":0}\n')
        if closed:
            self.write(str(path.with_name("pre-sleep.json").relative_to(self.root)), {
                "step": step, "post_sync": {}, "pre_sleep": {}, "verdict": "clean",
                "trace": {"path": str(path), "steps": 1, "host_seconds": 0.1},
            })
        return path

    def test_full_revisions_are_independent_and_survive_rotation(self):
        path = self.update()
        journal = self.journal()
        journal.poll()
        first = journal.latest[str(path.relative_to(self.root))]
        original = (self.output / first["object"]).read_bytes()
        self.update(value=2222)
        journal.poll()
        second = journal.latest[str(path.relative_to(self.root))]
        self.assertNotEqual(first["sha256"], second["sha256"])
        self.assertEqual((self.output / first["object"]).read_bytes(), original)
        self.assertNotEqual(path.stat().st_ino, (self.output / second["object"]).stat().st_ino)
        path.unlink()
        self.assertFalse(journal.poll()["historical_raw_receipt_gaps"])
        self.assertEqual(len([e for e in journal.events if e["event"] == "receipt"]), 2)

    def test_partial_rewrite_retains_previous_and_retries(self):
        path = self.update()
        journal = self.journal()
        journal.poll()
        old = journal.latest[str(path.relative_to(self.root))]
        path.write_text('{"rank":')
        status = journal.poll()
        self.assertIn(str(path.relative_to(self.root)), status["pending"])
        self.assertEqual(journal.latest[str(path.relative_to(self.root))], old)
        self.update(value=333)
        self.assertFalse(journal.poll()["pending"])

    def test_replacement_during_validation_is_not_archived(self):
        path = self.update()
        journal = self.journal()
        real = module.metadata

        def replace(value, fields):
            replacement = path.with_suffix(".new")
            replacement.write_text(path.read_text())
            replacement.replace(path)
            return real(value, fields)

        with mock.patch.object(module, "metadata", side_effect=replace):
            status = journal.poll()
        self.assertTrue(status["pending"])
        self.assertFalse(journal.latest)
        self.assertFalse(journal.poll()["pending"])

    def test_budget_and_disk_errors_are_explicit_and_do_not_touch_source(self):
        path = self.update()
        original = path.read_bytes()
        journal = self.journal(budget=10)
        status = journal.poll()
        self.assertIn("budget exhausted", next(iter(status["pending"].values())))
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(journal.latest)
        journal.close()
        self.opened.remove(journal)
        # Identity guards prevent silently increasing a cap on restart.
        with self.assertRaisesRegex(ValueError, "identity or budget"):
            self.journal(budget=20)

    def test_partial_bin_and_bad_identity_do_not_become_evidence(self):
        path = self.update()
        value = json.loads(path.read_text())
        value["rank"] = 7
        path.write_text(json.dumps(value))
        binary = self.root / ".trainer/rank0-pid100/step1/provenance-source.bin"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"x" * 35)
        journal = self.journal()
        self.assertEqual(len(journal.poll()["pending"]), 2)
        self.assertFalse(journal.latest)
        binary.write_bytes(b"x" * 36)
        journal.poll()
        self.assertEqual(journal.latest[str(binary.relative_to(self.root))]["metadata"]["record_count"], 1)

    def test_restart_recovers_tail_and_keeps_archived_records(self):
        self.update()
        journal = self.journal()
        journal.poll()
        first = dict(journal.latest)
        used = journal.used
        journal.close()
        self.opened.remove(journal)
        with (self.output / "events.jsonl").open("ab") as stream:
            stream.write(b'{"sequence":')
        (self.output / "objects/orphan").write_bytes(b"orphan")
        restarted = self.journal()
        self.assertEqual(restarted.latest, first)
        self.assertEqual(restarted.used, used)
        self.assertFalse((self.output / "objects/orphan").exists())
        self.assertFalse(restarted.poll()["pending"])

    def test_summary_seed_preserves_explicit_historical_gaps(self):
        self.update(update=7)
        seed = self.base / "monitor.json"
        gone = ".trainer/rank0-pid100/update1/after-step.json"
        seed.write_text(json.dumps({"artifact_root": str(self.root), "files": {gone: {"summary": "clean"}}}))
        journal = self.journal(seed_monitors=[seed])
        status = journal.poll()
        self.assertIn(gone, status["historical_raw_receipt_gaps"])
        self.assertEqual(status["initial_inventory"]["trainer_update"]["earlier_ordinals_raw_unavailable"], list(range(1, 7)))
        self.assertNotIn(gone, journal.latest)

    def test_single_observer_lock_and_workspace_guard(self):
        self.journal()
        with self.assertRaisesRegex(ValueError, "holds the lock"):
            self.journal()
        with self.assertRaisesRegex(ValueError, "outside"):
            module.Journal(self.root, self.run, self.root / "archive")

    def test_empty_rotated_engine_parent_is_not_receipt_history(self):
        (self.root / ".engine/step1").mkdir(parents=True)
        self.trace(step=2, closed=True)
        journal = self.journal()
        inventory = journal.poll()["initial_inventory"]["engine"]
        self.assertEqual(inventory["present_ordinals"], [2])
        self.assertEqual(inventory["earlier_ordinals_raw_unavailable"], [1])

    def test_clean_trace_and_client_history_are_never_retained(self):
        trace = self.trace(closed=True)
        client = self.root / ".client-300/step1/request-outputs.jsonl"
        client.parent.mkdir(parents=True)
        client.write_text('{"request_id":"x"}\n')
        before = trace.stat().st_nlink
        journal = self.journal()
        status = journal.poll()
        self.assertEqual(status["retained_traces"], 0)
        self.assertEqual(trace.stat().st_nlink, before)
        self.assertFalse(any(e.get("source", "").endswith(".jsonl") for e in journal.events))
        event = next(iter(journal.latest.values()))
        projected = json.loads((self.output / event["object"]).read_text())
        self.assertNotIn("trace", projected)
        self.assertIn("trace_reference", projected)

    def test_only_persistent_optimizer_hashes_remain(self):
        path = self.update()
        value = json.loads(path.read_text())
        value["hashes"] = {f"tensor/{key}/tile0": [i] for i, key in enumerate(
            ["model", "master", "state/exp_avg", "state/exp_avg_sq", "state/step",
             "gradient", "owned-gradient", "cpu-input-gradient"])}
        value["layout"]["tensor"].update(state_values={"step": 2}, interval=[0, 4], update_status="advanced")
        path.write_text(json.dumps(value))
        journal = self.journal()
        journal.poll()
        event = journal.latest[str(path.relative_to(self.root))]
        projected = json.loads((self.output / event["object"]).read_text())
        self.assertEqual(len(projected["hashes"]), 5)
        self.assertFalse(any("gradient" in key for key in projected["hashes"]))
        self.assertEqual(projected["layout"], value["layout"])
        self.assertFalse(projected["journal_projection"]["original_full_receipt_preserved"])
        self.assertNotEqual(event["sha256"], event["source_sha256"])

    def test_constants_are_deduplicated_and_budget_is_aggregate(self):
        path = self.trace(closed=True).with_name("pre-sleep.json")
        value = json.loads(path.read_text())
        value.update(post_sync_constants={"a": "x" * 1000}, pre_sleep_constants={"b": "y" * 1000})
        path.write_text(json.dumps(value, separators=(",", ":")))
        journal = self.journal(budget=path.stat().st_size)
        status = journal.poll()
        self.assertTrue(status["pending"])
        self.assertFalse(journal.latest)
        self.assertEqual(journal.used, 0)
        self.assertFalse(list((self.output / "objects").iterdir()))

    def test_equal_constants_use_one_component(self):
        path = self.trace(closed=True).with_name("pre-sleep.json")
        value = json.loads(path.read_text())
        value.update(post_sync_constants={"a": "x" * 100}, pre_sleep_constants={"a": "x" * 100})
        path.write_text(json.dumps(value))
        journal = self.journal()
        self.assertFalse(journal.poll()["pending"])
        event = next(iter(journal.latest.values()))
        self.assertEqual(event["components"][0], event["components"][1])
        self.assertEqual(len(journal.objects), 2)
        self.assertEqual(journal.used, event["bytes"] + event["components"][0]["bytes"])


if __name__ == "__main__":
    unittest.main()
