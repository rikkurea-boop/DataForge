"""Cross-check both layouts against independently computed weights."""
import tempfile
import unittest
from pathlib import Path

from dataforge_workbench.converter.formats.indexed import IndexedReader, pack
from dataforge_workbench.converter.formats.restore import export_safe
from dataforge_workbench.converter.formats.safe import SafeReader

from .test_oracle import check, checkpoint


class RoundTrip(unittest.TestCase):
    def test_layouts(self):
        for codec, alignment in (("raw", 8), ("zlib", 4096)):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = SafeReader(checkpoint(root))
                spec = dict(schema_version=1, id="demo.regression", version="1.0.0",
                            container="indexed_v1", magic_hex="4d4f45434f4c4431",
                            alignment=alignment, block_bytes=3, default_codec=codec,
                            rules=[dict(glob="embedding", group=0, codec="raw")])
                packed = root / "weights.demo"
                pack(source, spec, packed)
                archive = IndexedReader(packed)
                self.assertEqual(archive.read_range("linear.weight", 2, 2), b"\x00@")
                output = root / "restored"
                output.mkdir()
                dest = output / "model.safetensors"
                export_safe(archive, dest)
                restored = SafeReader(dest)
                values = {t.name: (t.dtype, list(t.shape),
                                   restored.read_range(t.name, 0, t.logical_size))
                          for t in restored.iter_tensors()}
                check(values, restored.inspect()["metadata"], [dest.name])
