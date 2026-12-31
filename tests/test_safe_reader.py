import json
import os
import tempfile
import unittest
from pathlib import Path

from dataforge_workbench.converter.formats.safe import MAX_BLOCK, MAX_HEADER, SafeReader


def write(path, header, size):
    raw = json.dumps(header).encode()
    with path.open("wb") as f:
        f.write(len(raw).to_bytes(8, "little") + raw)
        f.truncate(f.tell() + size)


def tensor(size=1):
    return dict(dtype="U8", shape=[size], data_offsets=[0, size])


class ReaderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "model"
        self.root.mkdir()
        self.one = self.root / "model.safetensors"

    def index(self, mapping, size=2):
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps(dict(weight_map=mapping, metadata=dict(total_size=size)))
        )

    @unittest.skipIf(os.name == "nt", "1 TiB sparse truncate requires POSIX sparse file support")
    def test_sparse(self):
        size = 1 << 40
        write(self.one, {"x": tensor(size)}, size)
        with self.one.open("r+b") as stream:
            stream.seek(-1, 2)
            stream.write(b"z")
        reader = SafeReader(self.root)
        self.assertEqual(next(reader.iter_tensors()).logical_size, size)
        self.assertEqual(reader.read_range("x", size-1, 1), b"z")
        for start, length in [(-1, 1), (0, MAX_BLOCK+1), (size, 1), (True, 1)]:
            with self.assertRaises(ValueError):
                reader.read_range("x", start, length)
        self.one.write_bytes(b"")
        with self.assertRaises(ValueError):
            reader.read_range("x", 0, 1)

    def test_shards(self):
        write(self.one, {"x": tensor(), "__metadata__": {"alias:y": "x"}}, 1)
        write(self.root / "b.safetensors", {"b": tensor()}, 1)
        (self.root / "config.json").write_text("{}")
        mapping = {"x": self.one.name, "b": "b.safetensors"}
        self.index(mapping)
        reader = SafeReader(self.root)
        self.assertEqual(reader.inspect()["aliases"], {"y": "x"})
        self.assertEqual(reader.inspect()["sidecars"], {"config.json": "{}"})
        self.assertEqual(reader.read_range("b", 0, 1), bytes(1))
        self.index(mapping, 3)
        with self.assertRaises(ValueError):
            SafeReader(self.root)
        self.index({**mapping, "c": "missing.safetensors"})
        with self.assertRaises(ValueError):
            SafeReader(self.root)

    def test_hostile(self):
        outside = self.root.parent / "evil.safetensors"
        write(outside, {"x": tensor()}, 1)
        for name in ["../evil.safetensors", str(outside), "C:/evil.safetensors"]:
            self.index({"x": name}, 1)
            with self.assertRaises(ValueError):
                SafeReader(self.root)
        try:
            self.one.symlink_to(outside)
        except OSError:
            self.skipTest("symlink unavailable")
        with self.assertRaises(ValueError):
            SafeReader(self.one)

    def test_invalid(self):
        for header in [{"x": tensor(), "y": tensor()}, {"x": tensor(2)},
                       {"x": dict(tensor(), dtype="F32")}, {"x": dict(tensor(), shape=[True])}]:
            write(self.one, header, 1)
            with self.assertRaises(ValueError):
                SafeReader(self.one)
        for raw in [(MAX_HEADER+1).to_bytes(8, "little"),
                    (13).to_bytes(8, "little") + b'{"x":1,"x":2}']:
            self.one.write_bytes(raw)
            with self.assertRaises(ValueError):
                SafeReader(self.one)
