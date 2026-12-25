"""Uncertainty of the comparisons: training runs and demand seeds are both sampled."""

from __future__ import annotations

import numpy as np
from scipy import stats

CONFIDENCE_PERCENTILES = (2.5, 97.5)


def hierarchical_bootstrap(diff: np.ndarray, n: int = 10_000, seed: int = 0):
    """Mean and 95 % interval of a (training seeds, demand seeds) matrix, resampling both."""
    diff = np.asarray(diff, dtype=float)
    runs, demands = diff.shape
    generator = np.random.default_rng(seed)
    rows = generator.integers(runs, size=(n, runs))
    columns = generator.integers(demands, size=(n, demands))
    means = diff[rows[:, :, None], columns[:, None, :]].mean(axis=(1, 2))
    low, high = np.percentile(means, CONFIDENCE_PERCENTILES)
    return float(diff.mean()), float(low), float(high)


def bootstrap_change(
    treatment: np.ndarray, reference: np.ndarray, n: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Percentage change of `treatment` against `reference`, with its 95 % interval.

    Both are (training seeds, demand seeds, scenarios); a baseline has one training seed. The
    change of every demand seed and scenario is taken against the mean of the reference runs,
    and all weigh the same. Training seeds are resampled within each side. Demand seeds are
    resampled whole, with all their scenarios, and jointly for both sides.
    """
    treatment, reference = np.asarray(treatment, float), np.asarray(reference, float)
    generator = np.random.default_rng(seed)
    demands = treatment.shape[1]
    columns = generator.integers(demands, size=(n, demands))
    runs = generator.integers(len(treatment), size=(n, len(treatment)))
    reference_runs = generator.integers(len(reference), size=(n, len(reference)))

    ratio = treatment[runs].mean(axis=1) / reference[reference_runs].mean(axis=1)
    changes = np.take_along_axis(ratio, columns[:, :, None], axis=1).mean(axis=(1, 2))
    low, high = np.percentile((changes - 1) * 100, CONFIDENCE_PERCENTILES)
    estimate = (treatment.mean(axis=0) / reference.mean(axis=0) - 1).mean() * 100
    return float(estimate), float(low), float(high)


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjustment of a family of p-values."""
    pvalues = np.asarray(pvalues, float)
    order = np.argsort(pvalues)
    adjusted = np.maximum.accumulate(pvalues[order] * (len(pvalues) - np.arange(len(pvalues))))
    result = np.empty_like(pvalues)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided signed-rank p-value of paired samples; 1 when they are identical."""
    difference = np.asarray(a, float) - np.asarray(b, float)
    if not difference.any():
        return 1.0
    return float(stats.wilcoxon(difference, alternative="two-sided").pvalue)
