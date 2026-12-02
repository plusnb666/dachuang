import unittest

import numpy as np

from experiments.domain_diagnostics import (
    choose_rbf_bandwidth,
    mmd_rbf,
    peak_hour_overlap,
    pearson_daily_profile,
)


class DomainDiagnosticTests(unittest.TestCase):
    def setUp(self):
        hours = np.arange(24, dtype=np.float64)
        load = 100.0 + 20.0 * np.sin((hours - 8.0) * np.pi / 12.0)
        self.domain = np.column_stack(
            [np.tile(load, 4), np.ones(96), np.ones(96) * 2, np.ones(96) * 3]
        )

    def test_identical_daily_profiles_have_correlation_one(self):
        self.assertAlmostEqual(
            pearson_daily_profile(self.domain[:, 0], self.domain[:, 0]), 1.0
        )

    def test_daily_profiles_align_to_actual_hour_of_day(self):
        profile = 100.0 + 20.0 * np.sin(
            (np.arange(24, dtype=np.float64) - 8.0) * np.pi / 12.0
        )
        source_position = np.arange(72)
        target_position = np.arange(72)
        source_hour = (source_position + 1) % 24
        target_hour = target_position % 24
        source_load = profile[source_hour]
        target_load = profile[target_hour]
        self.assertAlmostEqual(
            pearson_daily_profile(
                source_load,
                target_load,
                source_hour=source_hour,
                target_hour=target_hour,
            ),
            1.0,
        )

    def test_identical_samples_have_zero_mmd(self):
        self.assertAlmostEqual(
            mmd_rbf(self.domain, self.domain, bandwidth=1.0, seed=7), 0.0, places=7
        )

    def test_bandwidth_is_positive_and_deterministic(self):
        first = choose_rbf_bandwidth(self.domain, seed=7)
        second = choose_rbf_bandwidth(self.domain, seed=7)
        self.assertGreater(first, 0.0)
        self.assertEqual(first, second)

    def test_mmd_rejects_non_positive_bandwidth(self):
        for bandwidth in (0.0, np.nan, "invalid"):
            with self.subTest(bandwidth=bandwidth):
                with self.assertRaisesRegex(ValueError, "bandwidth"):
                    mmd_rbf(self.domain, self.domain, bandwidth=bandwidth)

    def test_constant_profiles_are_rejected_for_pearson(self):
        with self.assertRaises(ValueError):
            pearson_daily_profile(np.ones(48), np.ones(48))

    def test_identical_peak_hour_distributions_have_overlap_one(self):
        self.assertAlmostEqual(
            peak_hour_overlap(self.domain[:, 0], self.domain[:, 0]), 1.0
        )

    def test_monotonic_load_mapping_keeps_peak_hour_overlap(self):
        mapped = self.domain[:, 0] ** 2
        self.assertAlmostEqual(peak_hour_overlap(self.domain[:, 0], mapped), 1.0)

    def test_peak_hours_use_actual_calendar_days_and_hours(self):
        profile = 100.0 + 20.0 * np.sin(
            (np.arange(24, dtype=np.float64) - 8.0) * np.pi / 12.0
        )
        source_position = np.arange(72)
        target_position = np.arange(72)
        source_hour = (source_position + 1) % 24
        target_hour = target_position % 24
        source_day = (source_position + 1) // 24
        target_day = target_position // 24
        source_load = profile[source_hour]
        target_load = profile[target_hour]
        self.assertAlmostEqual(
            peak_hour_overlap(
                source_load,
                target_load,
                source_hour=source_hour,
                target_hour=target_hour,
                source_day=source_day,
                target_day=target_day,
            ),
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
