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
        (self.run / "run.log").write_text(f"Step 1: \n 'policy/grad_norm': '{value}',\n")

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


if __name__ == "__main__":
    unittest.main()
