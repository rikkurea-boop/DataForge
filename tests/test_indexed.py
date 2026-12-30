import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dataforge_workbench.converter.formats import TensorInfo
from dataforge_workbench.converter.formats.indexed import IndexedReader, pack


class Source:
    tensors = {"x": bytes(range(15)), "y": b"y" * 8, "empty": b""}

    def iter_tensors(self):
        for name, data in self.tensors.items():
            yield TensorInfo(name, (len(data),), "U8", len(data))

    def inspect(self):
        return {"metadata": {"label": "thử nghiệm"}}

    def read_range(self, name, offset, length):
        return self.tensors[name][offset:offset + length]


class IndexedTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "model"
        self.spec = dict(schema_version=1, id="local.demo", version="1.0.0",
                         container="indexed_v1", magic_hex="4d4f45434f4c4431",
                         alignment=16, block_bytes=5, default_codec="raw",
                         rules=[dict(glob="y", group=2, codec="zlib")])

    def test_round_trip(self):
        for codec, alignment in (("raw", 16), ("zlib", 1)):
            spec = dict(self.spec, default_codec=codec, alignment=alignment)
            source = Source()
            reader = IndexedReader(pack(source, spec, self.path.with_suffix("." + codec)))
            self.assertEqual(reader.spec, spec)
            self.assertEqual(reader.inspect(), source.inspect())
            self.assertCountEqual(source.iter_tensors(), reader.iter_tensors())
            for name, value in source.tensors.items():
                self.assertEqual(reader.read_range(name, 0, len(value)), value)
            with patch.object(reader, "_decode", wraps=reader._decode) as decode:
                self.assertEqual(reader.read_range("x", 4, 3), bytes([4, 5, 6]))
                self.assertEqual(decode.call_count, 2)
            with self.assertRaises(ValueError):
                reader.read_range("x", 0, 16)

    def test_corruption(self):
        raw = pack(Source(), self.spec, self.path).read_bytes()
        for pos in (0, 9, 16, -49, -41, -1):
            damaged = bytearray(raw)
            damaged[pos] ^= 1
            self.path.write_bytes(damaged)
            with self.subTest(pos=pos), self.assertRaises(ValueError):
                IndexedReader(self.path).verify()

    def test_atomic(self):
        checks = iter((False, False, True))
        with self.assertRaises(InterruptedError):
            pack(Source(), self.spec, self.path, cancel=lambda: next(checks))
        with patch("os.fsync", side_effect=OSError("disk full")), self.assertRaises(OSError):
            pack(Source(), self.spec, self.path)
        with patch.object(IndexedReader, "verify", side_effect=ValueError), self.assertRaises(ValueError):
            pack(Source(), self.spec, self.path)
        self.assertEqual(list(self.path.parent.iterdir()), [])
        self.path.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            pack(Source(), self.spec, self.path)
        self.assertEqual(self.path.read_bytes(), b"existing")
