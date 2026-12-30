"""Independent lossless oracle. Generate the checkpoint under a temporary directory.

Original data and regression fixture, Apache-2.0. No weights committed.
Revision ols-v1 uses exact least squares over the paired samples below.
No large external LLM required or covered by this test.
"""
import hashlib
import json
import struct
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

REVISION = "ols-v1"
SHA256 = "0bb67f0484c3446115f2912cf42c4d94c3aef7041d0840da53f87608d7a32dcc"
METADATA = {"revision": REVISION, "note": "Hồi quy", "alias:lm_head": "embedding"}
# Independent reference tensor values, little endian.
GOLDEN = {
    "linear.weight": ("F32", [1, 1], bytes.fromhex("00000040")),
    "linear.bias": ("F32", [], bytes.fromhex("0000803f")),
    "empty": ("F32", [0, 2], b""),
    "embedding": ("BF16", [2], bytes.fromhex("803f00c0")),
}


def train():
    xs, ys = [-2, -1, 0, 1, 2], [-2, -3, 3, 1, 6]
    slope = Fraction(sum(x*y for x, y in zip(xs, ys)), sum(x*x for x in xs))
    bias = Fraction(sum(ys), len(xs))
    return float(slope), float(bias)


def checkpoint(directory: Path) -> Path:
    slope, bias = train()
    payload = struct.pack("<ffHH", slope, bias, 0x3F80, 0xC000)
    header = {"__metadata__": dict(METADATA)}
    for name, dtype, shape, start, end in [
        ("linear.weight", "F32", [1, 1], 0, 4),
        ("linear.bias", "F32", [], 4, 8),
        ("empty", "F32", [0, 2], 8, 8),
        ("embedding", "BF16", [2], 8, 12),
    ]:
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, end])
    encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    path = directory / "model.safetensors"
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
    return path


def check(tensors, metadata, shards):
    if set(shards) != {"model.safetensors"}:
        raise ValueError("missing or unexpected shard")
    if metadata != METADATA:
        raise ValueError("metadata or alias")
    if tensors != GOLDEN:
        raise ValueError("tensor identity, shape, dtype or payload")


class OracleTests(unittest.TestCase):
    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            path = checkpoint(Path(root))
            data = path.read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), SHA256)
            end = 8 + int.from_bytes(data[:8], "little")
            header = json.loads(data[8:end])
            metadata = header.pop("__metadata__")
            tensors = {}
            for name, entry in header.items():
                start, stop = entry["data_offsets"]
                tensors[name] = entry["dtype"], entry["shape"], data[end+start:end+stop]
            check(tensors, metadata, [path.name])
            weight, bias = struct.unpack_from("<ff", data, end)
            self.assertEqual(weight * 3 + bias, 7)

    def test_corruption(self):
        shards = ["model.safetensors"]
        for bad in [
            {k: v for k, v in GOLDEN.items() if k != "empty"},
            dict(GOLDEN, empty=("F32", [2, 0], b"")),
            dict(GOLDEN, embedding=("BF16", [2], GOLDEN["embedding"][2][::-1])),
            dict(GOLDEN, embedding=("F16", [2], GOLDEN["embedding"][2])),
        ]:
            with self.assertRaisesRegex(ValueError, "tensor"):
                check(bad, METADATA, shards)
        with self.assertRaisesRegex(ValueError, "alias"):
            check(GOLDEN, {**METADATA, "alias:lm_head": "empty"}, shards)
        with self.assertRaisesRegex(ValueError, "shard"):
            check(GOLDEN, METADATA, [])
