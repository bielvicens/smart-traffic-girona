from __future__ import annotations

import numpy as np
import pytest

from girona_traffic.statistics import (
    bootstrap_change,
    hierarchical_bootstrap,
    holm,
    paired_wilcoxon,
)


def test_a_constant_difference_gives_a_degenerate_interval() -> None:
    mean, low, high = hierarchical_bootstrap(np.full((5, 20), -3.0))
    assert (mean, low, high) == (-3.0, -3.0, -3.0)


def test_centred_noise_gives_an_interval_that_contains_zero() -> None:
    noise = np.random.default_rng(1).normal(size=(5, 20))
    mean, low, high = hierarchical_bootstrap(noise - noise.mean())
    assert mean == pytest.approx(0)
    assert low < 0 < high


@pytest.mark.parametrize("axis", [0, 1], ids=["training seeds", "demand seeds"])
def test_both_axes_are_resampled(axis) -> None:
    shape = [1, 1]
    shape[axis] = (5, 20)[axis]
    diff = np.broadcast_to(np.arange(shape[axis], dtype=float).reshape(shape), (5, 20))

    mean, low, high = hierarchical_bootstrap(diff)

    assert low < mean < high


def test_the_interval_is_reproducible() -> None:
    diff = np.random.default_rng(2).normal(size=(3, 10))
    assert hierarchical_bootstrap(diff, seed=4) == hierarchical_bootstrap(diff, seed=4)


def test_the_change_is_a_percentage_of_the_reference_averaged_over_scenarios() -> None:
    reference = np.ones((1, 4, 2)) * [10.0, 100.0]
    treatment = np.ones((3, 4, 2)) * [5.0, 110.0]  # -50 % and +10 %

    assert bootstrap_change(treatment, reference, n=100) == pytest.approx((-20, -20, -20))


def test_the_demand_seeds_of_a_change_are_resampled() -> None:
    treatment = 90 + np.arange(20, dtype=float)[None, :, None] * np.ones((3, 1, 2))
    reference = np.full((1, 20, 2), 100.0)

    change, low, high = bootstrap_change(treatment, reference, n=2000)

    assert low < change < high


def test_demand_seeds_are_resampled_whole() -> None:
    """The scenarios of one demand seed stay together: here their effects cancel out."""
    effect = np.arange(20, dtype=float)
    treatment = 100 + np.stack([effect, -effect], axis=-1)[None]
    reference = np.full((1, 20, 2), 100.0)

    assert bootstrap_change(treatment, reference, n=500) == pytest.approx((0, 0, 0))


def test_the_uncertainty_of_the_reference_runs_widens_the_interval() -> None:
    treatment = np.full((3, 10, 2), 9.0)
    reference = np.stack([np.full((10, 2), value) for value in (8.0, 10.0, 12.0)])

    change, low, high = bootstrap_change(treatment, reference, n=2000)

    assert change == pytest.approx(-10)
    assert low < change < high


def test_holm_adjusts_step_by_step_and_never_lowers_a_later_value() -> None:
    assert holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.9, 0.5]).tolist() == pytest.approx([1.0, 1.0])


def test_paired_wilcoxon_is_two_sided_and_handles_no_difference() -> None:
    a = np.arange(1.0, 9.0)
    assert paired_wilcoxon(a + 1, a) == pytest.approx(2 / 2**8)
    assert paired_wilcoxon(a - 1, a) == pytest.approx(2 / 2**8)
    assert paired_wilcoxon(a, a) == 1.0
