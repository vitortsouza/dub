"""Testes de cache/lock de execucao."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from dubkit.utils import (PipelineError, acquire_lock, file_fingerprint, remove_quietly,
                          work_slug)


class LockTest(unittest.TestCase):
    def test_creates_and_blocks_concurrent(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            lock = acquire_lock(work)
            self.assertTrue(lock.exists())
            data = json.loads(lock.read_text(encoding="utf-8"))
            self.assertEqual(data["pid"], os.getpid())
            # simula outro processo vivo
            lock.write_text(json.dumps({"pid": os.getppid() or 1}), encoding="utf-8")
            with self.assertRaises(PipelineError):
                acquire_lock(work)
            remove_quietly(lock)

    def test_stale_lock_is_replaced(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            lock = work / ".lock"
            lock.write_text(json.dumps({"pid": 999999999}), encoding="utf-8")
            self.assertTrue(acquire_lock(work).exists())
            remove_quietly(lock)


class CacheIdentityTest(unittest.TestCase):
    def test_work_slug_differs_for_same_name_in_other_folder(self):
        with TemporaryDirectory() as tmp:
            a = Path(tmp) / "a" / "ep.mp4"
            b = Path(tmp) / "b" / "ep.mp4"
            a.parent.mkdir()
            b.parent.mkdir()
            a.write_bytes(b"x")
            b.write_bytes(b"x")
            self.assertNotEqual(work_slug(a), work_slug(b))
            self.assertEqual(work_slug(a), work_slug(a))

    def test_fingerprint_changes_with_content(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "f.bin"
            p.write_bytes(b"1")
            fp1 = file_fingerprint(p)
            p.write_bytes(b"22")
            fp2 = file_fingerprint(p)
            self.assertNotEqual(fp1, fp2)


if __name__ == "__main__":
    unittest.main()
