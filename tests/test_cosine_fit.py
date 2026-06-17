import math
import unittest

import numpy as np

from cosine_fit import (
    cosine_fit,
    find_best_lids_fit,
    lids_MSE,
    lids_mri,
    lids_mse,
    lids_pearson_r,
)


class CosineFitTests(unittest.TestCase):
    def test_cosine_fit_recovers_full_cycle_signal(self):
        period = 24
        time_index = np.arange(period * 4)
        a = 3.0
        b = -4.0
        offset = 12.0
        data = (
            a * np.cos(2 * np.pi * time_index / period)
            + b * np.sin(2 * np.pi * time_index / period)
            + offset
        )

        fitted, amplitude, phase, fitted_offset = cosine_fit(
            data,
            time_index,
            period,
        )

        np.testing.assert_allclose(fitted, data, atol=1e-12)
        self.assertAlmostEqual(amplitude, 5.0)
        self.assertAlmostEqual(phase, math.atan2(b, a))
        self.assertAlmostEqual(fitted_offset, offset)

    def test_lids_metrics_ignore_non_finite_pairs(self):
        lids = np.array([1.0, 2.0, np.nan, 4.0])
        fitted = np.array([1.0, 2.0, 3.0, 4.0])

        r, _ = lids_pearson_r(lids, fitted)

        self.assertAlmostEqual(r, 1.0)
        self.assertAlmostEqual(lids_mse(lids, fitted), 0.0)
        self.assertAlmostEqual(lids_MSE(lids, fitted), 0.0)
        self.assertAlmostEqual(lids_mri(lids, fitted, amplitude=2.0), 4.0)

    def test_find_best_lids_fit_selects_highest_mri_period(self):
        period = 60
        time_index = np.arange(period * 8)
        lids = 20 + 5 * np.cos(2 * np.pi * time_index / period)

        fit = find_best_lids_fit(lids, time_index, periods=[30, 60, 90])

        self.assertEqual(fit.period, period)
        np.testing.assert_allclose(fit.fitted_values, lids, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
