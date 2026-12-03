import unittest

import numpy as np

from monochrome_fill import fill_monochrome_gaps


class MonochromeFillTests(unittest.TestCase):
    def test_measured_gray_fills_all_eligible_gaps(self):
        rgb = np.array([[[0.2, 0.4, 0.6], [0, 0, 0], [np.nan, 0.4, 0.6]],
                        [[0, 0, 0], [np.nan] * 3, [np.nan] * 3]])
        before = rgb.copy()
        rgb_valid = np.array([[True, False, False], [True, False, False]])
        gray = np.array([[0.9, 0.25, 0], [0.3, 0.7, 0.8]])
        gray_valid = np.array([[True, True, True], [True, False, True]])
        footprint = np.array([[True, True, True], [True, True, False]])

        result, valid, fill = fill_monochrome_gaps(rgb, rgb_valid, gray, gray_valid, footprint)

        np.testing.assert_array_equal(fill, [[False, True, True], [False, False, False]])
        np.testing.assert_array_equal(valid, [[True, True, True], [True, False, False]])
        np.testing.assert_array_equal(result[rgb_valid], before[rgb_valid])
        np.testing.assert_array_equal(result[fill], [[0.25] * 3, [0] * 3])
        self.assertTrue(np.isnan(result[~valid]).all())
        np.testing.assert_array_equal(rgb, before)

    def test_missing_or_out_of_range_gray_remains_invalid(self):
        rgb = np.full((1, 3, 3), np.nan)
        valid = np.ones((1, 3), dtype=bool)
        gray = np.array([[np.nan, 1.1, -0.1]])

        result, output_valid, fill = fill_monochrome_gaps(rgb, valid, gray, valid, valid)

        self.assertFalse(output_valid.any())
        self.assertFalse(fill.any())
        self.assertTrue(np.isnan(result).all())

    def test_rejects_quality_flags_and_mismatched_grids(self):
        rgb = np.zeros((2, 2, 3))
        gray = np.zeros((2, 2))
        mask = np.ones((2, 2), dtype=bool)
        with self.assertRaisesRegex(ValueError, "boolean"):
            fill_monochrome_gaps(rgb, mask, gray, mask, mask.astype(int))
        with self.assertRaisesRegex(ValueError, "same grid"):
            fill_monochrome_gaps(rgb, mask, gray.T[:1], mask, mask)
