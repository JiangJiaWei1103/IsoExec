"""Concurrent extension initialization must never hide a published linker alias."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
from threading import Barrier
import unittest

from isoexec.ops.mm.mm_cublaslt import _publish_library_link


class LibraryLinkTest(unittest.TestCase):
    def test_concurrent_publish_keeps_alias_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / 'lib.so.13'
            target.write_bytes(b'library')
            alias = root / 'lib.so'
            _publish_library_link(alias, str(target))
            ready = Barrier(5)

            def publish():
                ready.wait()
                for _ in range(100):
                    _publish_library_link(alias, str(target))

            def read():
                ready.wait()
                for _ in range(2000):
                    self.assertEqual(alias.read_bytes(), b'library')

            with ThreadPoolExecutor(max_workers=5) as executor:
                futures = [executor.submit(publish) for _ in range(4)] + [executor.submit(read)]
                for future in futures:
                    future.result()
            self.assertEqual(alias.readlink(), target)
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['lib.so', 'lib.so.13'])

    def test_existing_alias_can_be_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            alias = Path(directory) / 'lib.so'
            alias.symlink_to('old.so')
            _publish_library_link(alias, 'new.so')
            self.assertEqual(alias.readlink(), Path('new.so'))
