import unittest
from unittest.mock import patch

from dataforge_workbench.converter.formats import TensorInfo
from dataforge_workbench.converter.formats.spec import plan, validate


class SpecTests(unittest.TestCase):
    def setUp(self):
        self.spec = {
            "schema_version": 1, "id": "local.test", "version": "1.0.0",
            "container": "indexed_v1", "magic_hex": "4d4f45434f4c4431",
            "alignment": 16, "block_bytes": 5, "default_codec": "raw",
            "rules": [{"glob": "z*", "group": 0, "codec": "raw"}],
        }
        self.items = [TensorInfo("a", (1,), "U8", 1), TensorInfo("z", (12,), "U8", 12)]

    def test_deterministic_offline_plan(self):
        with patch("builtins.open", side_effect=AssertionError):
            job = plan(self.spec, self.items)
            self.assertEqual(job, plan(dict(reversed(list(self.spec.items()))), reversed(self.items)))
        self.assertEqual([x["offset"] for x in job["tensors"]], [16, 64])
        self.assertEqual(job["rule_matches"], [1])
        self.assertEqual(job["index_offset"], 65)
        self.assertNotEqual(job["digest"], plan(self.spec, self.items, source_digest="other")["digest"])

    def test_deferred_offsets(self):
        self.spec["rules"][0]["codec"] = "zlib"
        job = plan(self.spec, self.items)
        self.assertIsNone(job["index_offset"])
        self.assertIsNone(job["tensors"][1]["offset"])
        self.spec["rules"].clear()
        self.assertEqual(len(job["spec"]["rules"]), 1)

    def test_schema_errors(self):
        for key, bad in [
            ("id", "bad"), ("version", "1"), ("alignment", 3), ("block_bytes", True),
            ("block_bytes", 33 << 20), ("magic_hex", "ff"), ("default_codec", "exec"),
            ("schema_version", 2), ("script", "bad"),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, r"\$\." + key):
                validate({**self.spec, key: bad})

    def test_conflict(self):
        self.spec["rules"].append({"glob": "*", "group": 2, "codec": "raw"})
        with self.assertRaisesRegex(ValueError, "conflict on z"):
            plan(self.spec, self.items)
