import numpy as np
import pytest

from harness.benchmarks.soil_carbon import simulate, turnover


SITE = dict(
    theta_wilting_point=0.1,
    theta_field_capacity=0.3,
    q10=2.5,
    initial_soc_kgCm2=24.0,
    initial_son_kgNm2=2.0,
    clay_fraction=0.3,
    pool_cn_ratios=[15.0, 40.0, 8.0, 12.0, 10.0],
)


def test_daily_carbon_and_nitrogen_budget_with_wet_and_dry_days():
    days = np.arange(365)
    litter = 2.5 + np.sin(days / 26)
    inputs = np.where(days % 2, litter / 80, litter / 10)
    c, n, flux = simulate(
        SITE, 16 + 20 * np.cos(days / 57), 0.2 + 0.19 * np.sin(days / 7), litter, inputs
    )
    assert c.shape == n.shape == (365, 5)
    assert flux.shape == (365, 3)
    assert min(c.min(), n.min(), flux[:, 0].min(), flux[:, 2].min()) >= 0
    np.testing.assert_allclose(
        np.diff(c.sum(axis=1), prepend=24000) + flux[:, 0], litter, atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(
        np.diff(n.sum(axis=1), prepend=2000) + flux[:, 1], inputs, atol=1e-9, rtol=0
    )
    assert np.any(flux[:, 0] > 0)
    assert np.any(flux[:, 2] > 0)


def test_dry_litter_stays_in_the_litter_pools():
    c, n, flux = simulate(SITE, [15, 25], [0.1, 0.02], [0, 1], [0, 0.05])
    assert not flux.any()
    np.testing.assert_allclose((c[1] - c[0])[2:], 0.0)
    np.testing.assert_allclose((n[1] - n[0])[2:], 0.0)
    assert (c[1] - c[0]).sum() == pytest.approx(1.0)
    assert (n[1] - n[0]).sum() == pytest.approx(0.05)


@pytest.mark.parametrize("clay", [0, 0.45, 1])
def test_each_donor_loses_some_carbon_to_respiration(clay):
    rates, transfer = turnover(clay)
    assert min(rates) > 0 and transfer.min() >= 0 and max(transfer.sum(axis=0)) < 1


@pytest.mark.parametrize(
    "override",
    [
        dict(clay_fraction=1.1),
        dict(theta_field_capacity=0.1),
        dict(pool_cn_ratios=[10] * 5),
        dict(pool_names=["other"] * 5),
        dict(q10=float("nan")),
        dict(initial_soc_kgCm2=0),
    ],
)
def test_invalid_soil_conditions(override):
    with pytest.raises(ValueError):
        simulate(SITE | override, [20], [0.22], [1], [0.1])


@pytest.mark.parametrize(
    "forcing",
    [
        ([1, 2], [0.22], [0], [0]),
        ([20], [0.22], [-1], [0]),
        ([20], [0.22], [1], [float("nan")]),
        ([], [], [], []),
        ([20], [1.2], [1], [0.1]),
    ],
)
def test_invalid_inputs(forcing):
    with pytest.raises(ValueError):
        simulate(SITE, *forcing)
