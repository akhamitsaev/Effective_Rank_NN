"""Checks for the rank-to-width rule used by iterative compression."""

import unittest

from src.methods.iteration_math import compression_percent, convergence, next_widths, rank_widths


class IterationMathTests(unittest.TestCase):
    def test_half_gap_example(self):
        channels = 64
        for measured_rank, expected in ((45, 55), (44, 50), (43, 47),
                                        (44, 46), (44, 45)):
            channels = next_widths([channels], [measured_rank])[0]
            self.assertEqual(channels, expected)

    def test_rank_targets_are_integer_and_within_widths(self):
        self.assertEqual(rank_widths([16, 32, 64], [6.63, 12.65, 45.59]),
                         [7, 13, 46])
        self.assertEqual(rank_widths([2, 1], [0.1, 1.5]), [1, 1])

    def test_no_regrowth(self):
        self.assertEqual(next_widths([5, 1], [10, 2]), [5, 1])

    def test_convergence_all_layers(self):
        self.assertTrue(convergence([45, 13], [44, 12])["converged"])
        self.assertFalse(convergence([47, 13], [44, 12])["converged"])
        self.assertEqual(convergence([47, 13], [44, 12])["remaining_channels"], 4)

    def test_parameter_compression(self):
        self.assertAlmostEqual(compression_percent(190766, 272474), 29.98745, places=4)


if __name__ == "__main__":
    unittest.main()
