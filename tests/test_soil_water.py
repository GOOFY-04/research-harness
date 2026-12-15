import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from harness.benchmarks.soil_water import simulate  # noqa: E402


def inputs(fraction=.55):
    profile = dict(n_layers=3, layer_thicknesses_m=[.1, .2, .6], layer_centers_m=[.05, .2, .6],
                   theta_sat=[.45, .43, .4], psi_sat_m=[-.3, -.25, -.4], b_param=[6., 7., 9.],
                   k_sat_m_s=[1e-6, .8e-6, .4e-6], theta_init=np.multiply(fraction, [.45, .43, .4]))
    site = dict(dt_seconds=3600, init_water_table_m=2.8, n_days=4, topo_index=7.5)
    return profile, site


@pytest.mark.parametrize("initial", [.42, .65, .95, 1.])
@pytest.mark.parametrize("rain", [[0., 0., 0., 0.], [25., 160., 0., 5.]])
def test_column_preserves_total_water_and_respects_demand(initial, rain):
    profile, site = inputs(initial)
    previous = profile["theta_init"].copy()
    demand = [2., 3., 1., 4.]
    moisture, table, fluxes = simulate(profile, site, rain, demand)
    assert moisture.shape == (4, 3) and table.shape == (4, 2) and fluxes.shape == (4, 6)
    assert (moisture > 0).all() and (moisture <= np.array(profile["theta_sat"]) + 1e-12).all()
    soil = np.r_[previous[None], moisture] @ profile["layer_thicknesses_m"] * 1000
    aquifer = np.r_[.2 * (10 - site["init_water_table_m"]) * 1000, table[:, 1]]
    infiltration, runoff, recharge, baseflow, drainage, et = fluxes.T
    np.testing.assert_allclose(np.diff(soil + aquifer), rain - runoff - baseflow - et, atol=1e-8)
    np.testing.assert_allclose(np.diff(aquifer), recharge - baseflow, atol=1e-8)
    assert (drainage >= np.maximum(0., recharge) - 1e-10).all()
    assert np.all(et >= 0) and np.all(et <= np.array(demand) + 1e-12)
    assert np.all(infiltration >= 0) and np.all(runoff >= 0)
    np.testing.assert_array_equal(profile["theta_init"], previous)


@pytest.mark.parametrize("name, value", [
    ("theta_init", [.6, .4, .4]), ("k_sat_m_s", [0., .01, .01]),
    ("psi_sat_m", [-.3, .4, -.4]), ("layer_centers_m", [0., .2, .1]),
    ("b_param", [np.nan] * 3), ("theta_sat", [.4]), ("n_layers", 1),
    ("n_days", 2), ("dt_seconds", 1007), ("init_water_table_m", -2), ("topo_index", np.inf)
])
def test_reject_incoherent_site_or_profile(name, value):
    profile, site = inputs()
    (profile if name in profile else site)[name] = value
    with pytest.raises(ValueError):
        simulate(profile, site, [0.] * 4, [1.] * 4)


@pytest.mark.parametrize("rain", [[np.nan] * 4, [-.1] * 4, [0.]])
def test_invalid_forcing(rain):
    with pytest.raises(ValueError, match="Forcings"):
        simulate(*inputs(), rain, [1.] * 4)
