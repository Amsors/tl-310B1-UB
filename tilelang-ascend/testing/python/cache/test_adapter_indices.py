# Licensed under the MIT License.
"""Exercise adapter index normalization without a device or a compiled runtime."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("adapter_base", ROOT / "tilelang/jit/adapter/base.py")
BASE = importlib.util.module_from_spec(SPEC)
PARAM = ModuleType("tilelang.engine.param")
PARAM.KernelParam = object
with patch.dict(sys.modules, {PARAM.__name__: PARAM}):
    SPEC.loader.exec_module(BASE)


class LocalAdapter(BASE.BaseKernelAdapter):
    def _convert_torch_func(self):
        return None


class TestAdapterIndexOwnership(unittest.TestCase):
    def test_factory_slots_survive_multiple_specializations(self):
        outputs = [-1, 0]
        workspace = [-2]
        for arity in (3, 5, 3):
            adapter = LocalAdapter(None, [None] * arity, outputs, workspace)
            self.assertEqual(adapter.result_idx, [arity - 1, 0])
            self.assertEqual(adapter.workspace_idx, [arity - 2])
            self.assertEqual(outputs, [-1, 0])
            self.assertEqual(workspace, [-2])

    def test_invalid_spec_does_not_partially_normalize(self):
        outputs = [-1, 3]
        with self.assertRaises(ValueError):
            LocalAdapter(None, [None] * 3, outputs, None)
        self.assertEqual(outputs, [-1, 3])

    def test_positive_indices_are_also_private(self):
        outputs = [0]
        adapter = LocalAdapter(None, [None] * 3, outputs, -1)
        adapter.result_idx.append(1)
        self.assertEqual(outputs, [0])
        self.assertEqual(adapter.workspace_idx, [2])


if __name__ == "__main__":
    unittest.main()
