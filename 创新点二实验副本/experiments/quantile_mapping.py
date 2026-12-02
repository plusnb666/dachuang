from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import QuantileTransformer, StandardScaler


def _validate_features(values, name):
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != 4:
        raise ValueError(f"{name} must be a non-empty 2-D array with four features")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


@dataclass
class QuantileDomainTransform:
    source_quantile: QuantileTransformer
    target_quantile: QuantileTransformer
    target_scaler: StandardScaler
    source_fit_rows: int
    target_fit_rows: int
    n_quantiles: list[int]
    source_tail_fraction: list[float]

    @classmethod
    def fit(cls, source_train, target_train, n_quantiles=1000):
        source = _validate_features(source_train, "source_train")
        target = _validate_features(target_train, "target_train")
        if (
            isinstance(n_quantiles, bool)
            or not isinstance(n_quantiles, (int, np.integer))
            or n_quantiles < 1
        ):
            raise ValueError("n_quantiles must be a positive integer")

        source_n = min(int(n_quantiles), len(source))
        target_n = min(int(n_quantiles), len(target))
        source_quantile = QuantileTransformer(
            n_quantiles=source_n,
            output_distribution="uniform",
            subsample=max(10000, len(source)),
            random_state=0,
        ).fit(source)
        target_quantile = QuantileTransformer(
            n_quantiles=target_n,
            output_distribution="uniform",
            subsample=max(10000, len(target)),
            random_state=0,
        ).fit(target)
        target_scaler = StandardScaler().fit(target)

        source_ranks = source_quantile.transform(source)
        source_tail_fraction = np.mean(
            (source_ranks <= 0.0) | (source_ranks >= 1.0), axis=0
        ).tolist()
        return cls(
            source_quantile=source_quantile,
            target_quantile=target_quantile,
            target_scaler=target_scaler,
            source_fit_rows=len(source),
            target_fit_rows=len(target),
            n_quantiles=[source_n, target_n],
            source_tail_fraction=source_tail_fraction,
        )

    def map_source_raw(self, values):
        source = _validate_features(values, "values")
        mapped = self.target_quantile.inverse_transform(
            self.source_quantile.transform(source)
        )
        return mapped.astype(np.float32)

    def transform_source(self, values):
        mapped = self.map_source_raw(values)
        return self.target_scaler.transform(mapped).astype(np.float32)

    def transform_target(self, values):
        target = _validate_features(values, "values")
        return self.target_scaler.transform(target).astype(np.float32)

    def inverse_target(self, values):
        try:
            target_scaled = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("values must contain numeric target values") from exc
        if (
            target_scaled.ndim != 2
            or target_scaled.shape[0] == 0
            or target_scaled.shape[1] not in (1, 4)
            or not np.isfinite(target_scaled).all()
        ):
            raise ValueError(
                "values must be finite [N, 1] load or [N, 4] feature values"
            )
        if target_scaled.shape[1] == 1:
            padded = np.zeros((len(target_scaled), 4), dtype=np.float64)
            padded[:, 0] = target_scaled[:, 0]
            restored = self.target_scaler.inverse_transform(padded)[:, :1]
        else:
            restored = self.target_scaler.inverse_transform(target_scaled)
        return restored.astype(np.float32)

    def metadata(self):
        return {
            "source_fit_rows": self.source_fit_rows,
            "target_fit_rows": self.target_fit_rows,
            "n_quantiles": self.n_quantiles.copy(),
            "source_tail_fraction": self.source_tail_fraction.copy(),
        }
