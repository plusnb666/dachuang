import numpy as np
from scipy.spatial.distance import cdist, pdist


def _validate_load(values, name):
    try:
        load = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if load.ndim != 1 or len(load) < 24:
        raise ValueError(f"{name} must be a one-dimensional series of at least 24 hours")
    if not np.isfinite(load).all():
        raise ValueError(f"{name} must contain only finite values")
    return load


def _validate_samples(values, name):
    try:
        samples = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D sample array")
    if not np.isfinite(samples).all():
        raise ValueError(f"{name} must contain only finite values")
    return samples


def _validate_sample_size(sample_size):
    if (
        isinstance(sample_size, bool)
        or not isinstance(sample_size, (int, np.integer))
        or sample_size < 1
    ):
        raise ValueError("sample_size must be a positive integer")


def pearson_daily_profile(source_load: np.ndarray, target_load: np.ndarray) -> float:
    source = _validate_load(source_load, "source_load")
    target = _validate_load(target_load, "target_load")
    source_days = source[: len(source) // 24 * 24].reshape(-1, 24)
    target_days = target[: len(target) // 24 * 24].reshape(-1, 24)
    source_profile = source_days.mean(axis=0)
    target_profile = target_days.mean(axis=0)
    source_centered = source_profile - source_profile.mean()
    target_centered = target_profile - target_profile.mean()
    denominator = np.linalg.norm(source_centered) * np.linalg.norm(target_centered)
    if denominator == 0.0:
        raise ValueError("daily load profiles must have non-zero variance")
    correlation = float(np.dot(source_centered, target_centered) / denominator)
    return float(np.clip(correlation, -1.0, 1.0))


def choose_rbf_bandwidth(
    pooled_scaled: np.ndarray, sample_size: int = 2000, seed: int = 0
) -> float:
    pooled = _validate_samples(pooled_scaled, "pooled_scaled")
    _validate_sample_size(sample_size)
    if len(pooled) > sample_size:
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(pooled), size=sample_size, replace=False)
        pooled = pooled[indices]
    squared_distances = pdist(pooled, metric="sqeuclidean")
    positive_distances = squared_distances[squared_distances > 0.0]
    if len(positive_distances) == 0:
        raise ValueError("pooled samples must contain at least two distinct rows")
    return float(np.sqrt(np.median(positive_distances)))


def mmd_rbf(
    source_scaled: np.ndarray,
    target_scaled: np.ndarray,
    bandwidth: float,
    sample_size: int = 2000,
    seed: int = 0,
) -> float:
    source = _validate_samples(source_scaled, "source_scaled")
    target = _validate_samples(target_scaled, "target_scaled")
    _validate_sample_size(sample_size)
    if source.shape[1] != target.shape[1]:
        raise ValueError("source_scaled and target_scaled must have equal feature counts")
    try:
        bandwidth = float(bandwidth)
    except (TypeError, ValueError) as exc:
        raise ValueError("bandwidth must be finite and positive") from exc
    if not np.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError("bandwidth must be finite and positive")

    if len(source) > sample_size or len(target) > sample_size:
        count = min(len(source), len(target), sample_size)
        rng = np.random.default_rng(seed)
        source = source[rng.choice(len(source), size=count, replace=False)]
        target = target[rng.choice(len(target), size=count, replace=False)]

    denominator = 2.0 * bandwidth**2
    k_xx = np.exp(-cdist(source, source, metric="sqeuclidean") / denominator)
    k_yy = np.exp(-cdist(target, target, metric="sqeuclidean") / denominator)
    k_xy = np.exp(-cdist(source, target, metric="sqeuclidean") / denominator)
    mmd_squared = float(k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean())
    return float(np.sqrt(max(mmd_squared, 0.0)))


def peak_hour_overlap(source_load: np.ndarray, target_load: np.ndarray) -> float:
    source = _validate_load(source_load, "source_load")
    target = _validate_load(target_load, "target_load")
    source_days = source[: len(source) // 24 * 24].reshape(-1, 24)
    target_days = target[: len(target) // 24 * 24].reshape(-1, 24)
    source_peaks = np.argmax(source_days, axis=1)
    target_peaks = np.argmax(target_days, axis=1)
    source_distribution = np.bincount(source_peaks, minlength=24) / len(source_peaks)
    target_distribution = np.bincount(target_peaks, minlength=24) / len(target_peaks)
    return float(np.minimum(source_distribution, target_distribution).sum())
