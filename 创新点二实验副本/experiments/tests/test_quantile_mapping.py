import unittest

import numpy as np

from experiments.quantile_mapping import QuantileDomainTransform


class QuantileDomainTransformTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.source_train = np.column_stack(
            [rng.normal(100.0 + i, 20.0 + i, 600) for i in range(4)]
        ).astype(np.float32)
        self.target_train = np.column_stack(
            [rng.normal(1000.0 + 2 * i, 4.0 + i, 168) for i in range(4)]
        ).astype(np.float32)

    def test_source_features_map_to_target_marginals(self):
        transform = QuantileDomainTransform.fit(
            self.source_train, self.target_train, n_quantiles=100
        )
        mapped = transform.map_source_raw(self.source_train)
        for feature in range(4):
            source_q = np.quantile(mapped[:, feature], [0.1, 0.5, 0.9])
            target_q = np.quantile(self.target_train[:, feature], [0.1, 0.5, 0.9])
            np.testing.assert_allclose(source_q, target_q, rtol=0.15, atol=1.0)

    def test_source_and_target_use_the_same_target_scaler(self):
        transform = QuantileDomainTransform.fit(
            self.source_train, self.target_train, n_quantiles=100
        )
        mapped_source_scaled = transform.transform_source(self.source_train)
        target_scaled = transform.transform_target(self.target_train)
        self.assertEqual(mapped_source_scaled.shape, self.source_train.shape)
        self.assertEqual(target_scaled.shape, self.target_train.shape)
        np.testing.assert_allclose(
            transform.target_scaler.mean_, self.target_train.mean(axis=0), rtol=1e-5
        )
        self.assertEqual(transform.metadata()["source_fit_rows"], 600)
        self.assertEqual(transform.metadata()["target_fit_rows"], 168)

    def test_inverse_target_round_trip_preserves_physical_values(self):
        transform = QuantileDomainTransform.fit(
            self.source_train, self.target_train, n_quantiles=100
        )
        scaled = transform.transform_target(self.target_train)
        restored = transform.inverse_target(scaled)
        np.testing.assert_allclose(restored, self.target_train, rtol=1e-5, atol=1e-4)

    def test_inverse_target_restores_single_load_predictions(self):
        transform = QuantileDomainTransform.fit(
            self.source_train, self.target_train, n_quantiles=100
        )
        scaled_load = transform.transform_target(self.target_train)[:, :1]
        restored_load = transform.inverse_target(scaled_load)
        np.testing.assert_allclose(
            restored_load, self.target_train[:, :1], rtol=1e-5, atol=1e-4
        )

    def test_test_values_do_not_refit_target_statistics(self):
        transform = QuantileDomainTransform.fit(
            self.source_train, self.target_train, n_quantiles=100
        )
        test = np.full((3, 4), 1.0e8, dtype=np.float32)
        transformed = transform.transform_target(test)
        self.assertEqual(transform.target_fit_rows, len(self.target_train))
        self.assertTrue(np.isfinite(transformed).all())

    def test_fit_rejects_non_finite_training_values(self):
        source_with_nan = self.source_train.copy()
        source_with_nan[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            QuantileDomainTransform.fit(source_with_nan, self.target_train)

    def test_fit_rejects_non_positive_quantile_count(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            QuantileDomainTransform.fit(
                self.source_train, self.target_train, n_quantiles=0
            )


if __name__ == "__main__":
    unittest.main()
