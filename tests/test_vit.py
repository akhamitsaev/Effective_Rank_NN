"""CPU-only checks for ViT FFN compression and rank measurement."""
import unittest

import torch

from src.models.vit_tiny import (ViTTiny, compressed_copy, matched_l1_widths,
                      matched_uniform_widths, model_parameters, parameters_at_widths)
from experiments.stage_03_compression.run_vit import TokenSpectrum


class TestViTCompression(unittest.TestCase):
    def test_compressed_shape_and_parameter_count(self):
        full = ViTTiny()
        widths = [384] * 12
        compressed = compressed_copy(full, widths)
        self.assertEqual(model_parameters(compressed), parameters_at_widths(full, widths))
        self.assertLess(model_parameters(compressed), model_parameters(full))
        with torch.no_grad():
            output = compressed(torch.zeros(2, 3, 32, 32))
        self.assertEqual(tuple(output.shape), (2, 10))

    def test_match_parameter_budget(self):
        full = ViTTiny()
        target_widths = [512] * 12
        target_parameters = parameters_at_widths(full, target_widths)
        for func in (matched_uniform_widths, matched_l1_widths):
            actual_widths = func(full, target_parameters)
            self.assertEqual(parameters_at_widths(full, actual_widths), target_parameters)
            self.assertTrue(all(1 <= x <= 768 for x in actual_widths))

    def test_token_rank(self):
        stats = TokenSpectrum(4, torch.device("cpu"))
        stats.update(torch.randn(5, 6, 4))
        for mode in ("spatial", "pooled"):
            rank = stats.rank(mode)
            self.assertGreaterEqual(rank, 1)
            self.assertLessEqual(rank, 4.0001)


if __name__ == "__main__":
    unittest.main()
