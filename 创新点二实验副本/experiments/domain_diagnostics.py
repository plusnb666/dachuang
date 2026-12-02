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


def _validate_hour_index(values, length, name):
    if values is None:
        return np.arange(length, dtype=np.int64) % 24
    try:
        hours = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain integer hour-of-day values") from exc
    if (
        hours.ndim != 1
        or len(hours) != length
        or not np.isfinite(hours).all()
        or not np.equal(hours, np.floor(hours)).all()
        or np.any(hours < 0)
        or np.any(hours > 23)
    ):
        raise ValueError(f"{name} must contain one integer hour in [0, 23] per row")
    return hours.astype(np.int64)


def _validate_day_index(values, length, name):
    if values is None:
        return np.arange(length, dtype=np.int64) // 24
    try:
        days = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain integer day keys") from exc
    if (
        days.ndim != 1
        or len(days) != length
        or not np.isfinite(days).all()
        or not np.equal(days, np.floor(days)).all()
    ):
        raise ValueError(f"{name} must contain one integer day key per row")
    return days.astype(np.int64)


def _daily_peak_distribution(load, hours, days, name):
    order = np.argsort(days, kind="stable")
    sorted_days = days[order]
    _, starts, counts = np.unique(
        sorted_days, return_index=True, return_counts=True
    )
    peak_hours = []
    for start, count in zip(starts, counts):
        indexes = order[start : start + count]
        if count != 24 or len(np.unique(hours[indexes])) != 24:
            continue
        peak_index = indexes[np.argmax(load[indexes])]
        peak_hours.append(hours[peak_index])
    if not peak_hours:
        raise ValueError(f"{name} must contain at least one complete day")
    return np.bincount(peak_hours, minlength=24) / len(peak_hours)


def pearson_daily_profile(
    source_load: np.ndarray,
    target_load: np.ndarray,
    source_hour=None,
    target_hour=None,
) -> float:
    source = _validate_load(source_load, "source_load")
    target = _validate_load(target_load, "target_load")
    source_hours = _validate_hour_index(source_hour, len(source), "source_hour")
    target_hours = _validate_hour_index(target_hour, len(target), "target_hour")
    source_counts = np.bincount(source_hours, minlength=24)
    target_counts = np.bincount(target_hours, minlength=24)
    if np.any(source_counts == 0) or np.any(target_counts == 0):
        raise ValueError("both domains must include observations for all 24 hours")
    source_profile = np.bincount(source_hours, weights=source, minlength=24) / source_counts
    target_profile = np.bincount(target_hours, weights=target, minlength=24) / target_counts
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


def peak_hour_overlap(
    source_load: np.ndarray,
    target_load: np.ndarray,
    source_hour=None,
    target_hour=None,
    source_day=None,
    target_day=None,
) -> float:
    source = _validate_load(source_load, "source_load")
    target = _validate_load(target_load, "target_load")
    source_hours = _validate_hour_index(source_hour, len(source), "source_hour")
    target_hours = _validate_hour_index(target_hour, len(target), "target_hour")
    source_days = _validate_day_index(source_day, len(source), "source_day")
    target_days = _validate_day_index(target_day, len(target), "target_day")
    source_distribution = _daily_peak_distribution(
        source, source_hours, source_days, "source_load"
    )
    target_distribution = _daily_peak_distribution(
        target, target_hours, target_days, "target_load"
    )
    return float(np.minimum(source_distribution, target_distribution).sum())
