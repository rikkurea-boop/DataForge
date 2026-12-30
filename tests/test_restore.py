import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dataforge_workbench.converter.formats.api import TensorInfo
from dataforge_workbench.converter.formats.restore import export_safe, export_safe_directory
from dataforge_workbench.converter.formats.safe import SafeReader


class Source:
    def inspect(self):
        return {"metadata": {"note": "Việt"}, "aliases": {"y": "x"},
                "sidecars": {"config.json": '{"name":"mô hình"}'}}

    def iter_tensors(self):
        yield TensorInfo("empty", (0,), "U8", 0)
        yield TensorInfo("x", (5,), "U8", 5)

    def read_range(self, name, offset, length):
        return b"abcde"[offset:offset+length]


class RestoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = Source()
        self.out = self.root / "model"

    def test_single(self):
        with patch("dataforge_workbench.converter.formats.restore.MAX_BLOCK", 2):
            export_safe(self.src, self.out)
        reader = SafeReader(self.out)
        self.assertEqual(reader.read_range("x", 0, 5), b"abcde")
        self.assertEqual(reader.inspect()["aliases"], {"y": "x"})
        self.assertEqual(reader.inspect()["metadata"]["note"], "Việt")
        self.assertEqual(reader.inspect()["sidecars"], {})
        with self.assertRaises(FileExistsError):
            export_safe(self.src, self.out)

    def test_directory(self):
        export_safe_directory(self.src, self.out)
        reader = SafeReader(self.out)
        self.assertEqual(reader.inspect()["sidecars"], self.src.inspect()["sidecars"])
        with self.assertRaises(FileExistsError):
            export_safe_directory(self.src, self.out)

    def test_failures(self):
        with patch.object(self.src, "read_range", return_value=b""):
            with self.assertRaises(ValueError):
                export_safe(self.src, self.out)
        with patch.object(self.src, "inspect", return_value={"sidecars": {"../x": "{}"}}):
            with self.assertRaises(ValueError):
                export_safe_directory(self.src, self.out)
        with patch.object(SafeReader, "read_range", return_value=b"xxxxx"):
            with self.assertRaises(ValueError):
                export_safe(self.src, self.out)
        with patch("os.link", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                export_safe_directory(self.src, self.out)
        self.assertEqual(list(self.root.iterdir()), [])
