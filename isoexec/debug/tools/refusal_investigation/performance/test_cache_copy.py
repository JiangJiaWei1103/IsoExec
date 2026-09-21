"""CPU-only cache ownership, source qualification and relocation checks."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1]))
try:
    from cache_copy import clone_cache
    from clone_performance_cache import FAMILIES
    from clone_performance_cache import clone as clone_performance
    from clone_tiny_cache import clone as clone_tiny
finally:
    sys.path.pop(0)
    sys.path.pop(0)


class CacheCopyTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/mnt/local_store", prefix="cache-copy-cpu-")
        self.root = Path(self.temp.name)
        self.source = self.root / "source" / "build"
        for family in FAMILIES[:6]:
            (self.source / family).mkdir(parents=True)
        triton = self.source / "triton" / "key"
        triton.mkdir(parents=True)
        self.binary = triton / "kernel.cubin"
        self.binary.write_bytes(b"fixture binary")
        self.group = triton / "__grp__kernel.json"
        self.group.write_text(json.dumps({"child_paths": {"cubin": str(self.binary)}}))

    def tearDown(self):
        self.temp.cleanup()

    def test_private_bytes_and_relocated_group(self):
        target = self.root / "copy" / "build"
        before = self.group.read_bytes()
        receipt = clone_cache(self.source, target)
        copy = target / self.binary.relative_to(self.source)
        self.assertEqual(copy.read_bytes(), self.binary.read_bytes())
        self.assertNotEqual(copy.stat().st_ino, self.binary.stat().st_ino)
        group = json.loads((target / self.group.relative_to(self.source)).read_text())
        self.assertEqual(group["child_paths"]["cubin"], str(copy.resolve()))
        self.assertEqual(self.group.read_bytes(), before)
        self.assertTrue(receipt["source_unchanged"])

    def test_tiny_requires_success_and_refusal_verification(self):
        run = self.source.parent
        (run / "exit.json").write_text('{"exit_code": 1}')
        with self.assertRaisesRegex(ValueError, "exit successfully"):
            clone_tiny(run, self.root / "out")
        (run / "exit.json").write_text('{"exit_code": 0}')
        (run / "refusal-integration-gate.json").write_text('{"status": "FAIL"}')
        with self.assertRaisesRegex(ValueError, "pass refusal"):
            clone_tiny(run, self.root / "out")
        (run / "refusal-integration-gate.json").write_text('{"status": "PASS"}')
        self.assertEqual(clone_tiny(run, self.root / "out")["copied_files"], 2)

    def test_performance_keeps_native_helper_exclusion(self):
        native = self.source / "cublaslt"
        native.mkdir()
        (native / "helper.so").write_bytes(b"native helper")
        receipt = clone_performance(self.source, self.root / "out")
        self.assertFalse((self.root / "out/build/cublaslt").exists())
        self.assertEqual(receipt["relocated_triton_groups"], 1)
        self.assertTrue(receipt["all_copy_hashes_verified"])

    def test_existing_and_nested_destination_refused(self):
        for target in (self.source, self.source / "nested"):
            with self.assertRaises(ValueError):
                clone_cache(self.source, target)

    def test_symlink_and_external_group_refused(self):
        link = self.source / "link"
        link.symlink_to(self.binary)
        with self.assertRaisesRegex(ValueError, "symlink"):
            clone_cache(self.source, self.root / "symlink-copy")
        link.unlink()
        self.group.write_text(json.dumps({"child_paths": {"cubin": "/outside/kernel.cubin"}}))
        with self.assertRaisesRegex(ValueError, "different cache"):
            clone_cache(self.source, self.root / "external-copy")

    def test_both_standalone_clis_import_without_runtime(self):
        root = Path(__file__).parents[1]
        for path in (root / "clone_tiny_cache.py", root / "performance/clone_performance_cache.py"):
            code = "import runpy,sys;sys.path.insert(0,sys.argv[1]);sys.argv=[sys.argv[2],'--help'];\ntry: runpy.run_path(sys.argv[0],run_name='__main__')\nexcept SystemExit as e: assert e.code==0\nassert 'torch' not in sys.modules;assert 'isoexec' not in sys.modules"
            subprocess.run(
                [sys.executable, "-B", "-c", code, str(path.parent), str(path)], check=True, capture_output=True
            )


if __name__ == "__main__":
    unittest.main()
