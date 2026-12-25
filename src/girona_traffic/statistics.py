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
    low, high = np.percentile(
        resampled_changes(treatment, reference, n, seed), CONFIDENCE_PERCENTILES
    )
    estimate = (treatment.mean(axis=0) / reference.mean(axis=0) - 1).mean() * 100
    return float(estimate), float(low), float(high)


def _resample(
    treatment: np.ndarray, reference: np.ndarray, n: int, seed: int, same_weights: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Both sides averaged over resampled training runs, and the resampled demand seeds.

    With `same_weights`, run i of one side is run i of the other and they are drawn together.
    """
    generator = np.random.default_rng(seed)
    demands = treatment.shape[1]
    columns = generator.integers(demands, size=(n, demands))
    runs = generator.integers(len(treatment), size=(n, len(treatment)))
    reference_runs = generator.integers(len(reference), size=(n, len(reference)))
    if same_weights:
        reference_runs = runs
    return (
        treatment[runs].mean(axis=1),
        reference[reference_runs].mean(axis=1),
        columns[:, :, None],
    )


def resampled_changes(
    treatment: np.ndarray, reference: np.ndarray, n: int = 10_000, seed: int = 0
) -> np.ndarray:
    """The bootstrap draws of `bootstrap_change`, in percent."""
    ours, theirs, columns = _resample(treatment, reference, n, seed)
    changes = np.take_along_axis(ours / theirs, columns, axis=1).mean(axis=(1, 2))
    return (changes - 1) * 100


def resampled_log_ratios(
    treatment: np.ndarray, reference: np.ndarray, n: int = 10_000, seed: int = 0
) -> tuple[float, np.ndarray]:
    """Geometric mean of the ratios as a percentage change, and its bootstrap draws.

    The logarithm is taken of every episode, before any average, so a lock counts the same on
    either side and the sign flips if the sides are swapped. A rare lock weighs little: report
    the collapse rate next to it.
    """
    ours, theirs, columns = _resample(np.log(treatment), np.log(reference), n, seed)
    draws = np.take_along_axis(ours - theirs, columns, axis=1).mean(axis=(1, 2))
    estimate = np.log(treatment).mean() - np.log(reference).mean()
    return float(np.expm1(estimate) * 100), np.expm1(draws) * 100


def resampled_ratios_of_means(
    treatment: np.ndarray, reference: np.ndarray, n: int = 10_000, seed: int = 0
) -> tuple[float, np.ndarray]:
    """Percentage change of the mean over demand seeds, averaged over scenarios, and its draws.

    Rare locks do not cancel out here either: it is positive on average between two identical
    controllers, though less than `bootstrap_change`.
    """
    ours, theirs, columns = _resample(treatment, reference, n, seed)
    ours = np.take_along_axis(ours, columns, axis=1).mean(axis=1)
    theirs = np.take_along_axis(theirs, columns, axis=1).mean(axis=1)
    estimate = treatment.mean(axis=(0, 1)) / reference.mean(axis=(0, 1))
    return float((estimate.mean() - 1) * 100), ((ours / theirs).mean(axis=1) - 1) * 100


def resampled_differences(
    treatment: np.ndarray,
    reference: np.ndarray,
    same_weights: bool = False,
    n: int = 10_000,
    seed: int = 0,
) -> tuple[float, np.ndarray]:
    """Difference of two rates in percentage points, and its bootstrap draws."""
    ours, theirs, columns = _resample(treatment, reference, n, seed, same_weights)
    draws = np.take_along_axis(ours - theirs, columns, axis=1).mean(axis=(1, 2)) * 100
    return float((treatment.mean() - reference.mean()) * 100), draws


def two_sided_pvalue(draws: np.ndarray) -> float:
    """Bootstrap p-value of no effect: twice the share of draws on the less likely side of zero."""
    beyond = min((draws <= 0).sum(), (draws >= 0).sum())
    return float(min(1.0, 2 * (beyond + 1) / (len(draws) + 1)))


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
