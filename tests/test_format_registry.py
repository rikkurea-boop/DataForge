import unittest
from unittest.mock import Mock

from dataforge_workbench.converter.formats import (
    FormatAdapter,
    FormatRef,
    FormatRegistry,
    TensorInfo,
)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = FormatRegistry()
        self.factory = Mock(side_effect=AssertionError("unexpected adapter execution"))
        self.adapter = FormatAdapter(
            FormatRef.parse("local.demo@1.0.0"), b"DEMO", reader=self.factory
        )
        self.registry.register(self.adapter)

    def test_isolated_lookup(self):
        other = FormatRegistry()
        second = FormatAdapter(FormatRef.parse("local.alt@1.0.0"), b"DEMO", self.factory)
        other.register(second)
        self.assertIs(other.detect(b"DEMO"), second)
        self.assertIs(self.registry.detect(b"DEMOdata"), self.adapter)
        self.assertIs(self.registry.resolve(str(self.adapter.ref)), self.adapter)
        with self.assertRaisesRegex(LookupError, "FORMAT_UNKNOWN"):
            other.resolve(self.adapter.ref)
        self.factory.assert_not_called()

    def test_version_and_collision(self):
        with self.assertRaisesRegex(ValueError, "FORMAT_DUPLICATE"):
            self.registry.register(self.adapter)
        with self.assertRaisesRegex(LookupError, "VERSION_UNSUPPORTED"):
            self.registry.resolve("local.demo@2.0.0")
        self.registry.register(FormatAdapter(FormatRef.parse("local.demo@2.0.0"), b"DE", self.factory))
        self.assertEqual(self.registry.max_magic_bytes, 4)
        with self.assertRaisesRegex(LookupError, "FORMAT_AMBIGUOUS"):
            self.registry.detect(b"DEMO")
        self.factory.assert_not_called()

    def test_write_only(self):
        self.registry.register(FormatAdapter(FormatRef.parse("local.out@1.0.0"), b"O", writer=self.factory))
        with self.assertRaisesRegex(LookupError, "FORMAT_UNKNOWN"):
            self.registry.detect(b"O")

    def test_validation(self):
        for value in ("local.bad", "a.b@1.00.0", "local../path@1.0.0"):
            with self.assertRaises(ValueError):
                FormatRef.parse(value)
        with self.assertRaises(ValueError):
            FormatAdapter(self.adapter.ref, b"", reader=self.factory)
        with self.assertRaises(ValueError):
            TensorInfo("x", (-1,), "BF16", 2)
        self.assertEqual(TensorInfo("x", (), "BF16", 2).shape, ())
