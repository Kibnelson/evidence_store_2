"""CPU regression checks for row selection and causal attention in MP Blend."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import torch


def load_model_functions():
    """Load the adapter with only its CUDA/vLLM imports stubbed."""
    connector = ModuleType("es2_mp_blend.connector")
    connector.load_mp_blend = lambda *args: None
    context = ModuleType("vllm.forward_context")
    context.get_forward_context = lambda: None
    context.is_forward_context_available = lambda: False
    qwen3 = ModuleType("vllm.model_executor.models.qwen3")
    qwen3.Qwen3ForCausalLM = object
    modules = {module.__name__: module for module in (connector, context, qwen3)}

    path = Path(__file__).resolve().parents[1] / "es2_mp_blend" / "model.py"
    spec = importlib.util.spec_from_file_location("blend_under_test", path)
    model = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(model)
    return model


class BlendModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model_functions()

    def test_selection_keeps_misses_and_tail_and_uses_key_deviation(self):
        keys = torch.tensor([50.0, 1.0, 4.0, 3.0, 0.01]).reshape(-1, 1, 1)
        cached = torch.zeros_like(keys)
        candidates = torch.tensor([False, True, True, True, False])
        active, count = self.model.select_recompute_rows(keys, cached, candidates, 0.5)
        self.assertEqual(count, 1)
        self.assertEqual(active.tolist(), [0, 2, 4])

        active, count = self.model.select_recompute_rows(keys, cached, candidates, 1.0)
        self.assertEqual(count, 3)
        self.assertEqual(active.tolist(), [0, 1, 2, 3, 4])

    def test_grouped_attention_uses_original_positions_across_tiles(self):
        generator = torch.Generator().manual_seed(9)
        query = torch.randn(3, 4, 2, generator=generator)
        key = torch.randn(6, 2, 2, generator=generator)
        value = torch.randn(6, 2, 2, generator=generator)
        query_positions = torch.tensor([1, 3, 5])
        key_positions = torch.arange(6)
        scale = 2**-0.5
        expected = []
        for row, position in zip(query, query_positions, strict=True):
            rows = int(position) + 1
            visible_keys = key[:rows].repeat_interleave(2, dim=1)
            visible_values = value[:rows].repeat_interleave(2, dim=1)
            scores = torch.einsum("hd,khd->hk", row, visible_keys) * scale
            expected.append(
                torch.einsum("hk,khd->hd", scores.softmax(-1), visible_values)
            )

        with patch.object(self.model, "ATTENTION_QUERY_TILE", 2):
            output = self.model.attend_at_positions(
                query, key, value, query_positions, key_positions, scale
            )
        torch.testing.assert_close(output, torch.stack(expected).flatten(1))


if __name__ == "__main__":
    unittest.main()
