from math import exp

import pytest

from harness.benchmarks.leaf_exchange import leaf_response


LEAF = dict(pathway="C3", vcmax25=77., bb_slope=9., bb_intercept=.02, alpha_q=.055, n_factor=.9)
AIR = dict(t_air_K=298.15, p_atm_Pa=100000., co2_pa=42., o2_pa=21000., vpd_Pa=1000., rb_sm=45., btran=.8)


@pytest.mark.parametrize("path", ["C3", "C4"])
@pytest.mark.parametrize("light", [0., 1., 75., 900.])
def test_biochemistry_and_both_diffusion_resistances_agree(path, light):
    params = dict(LEAF, pathway=path)
    v = 77 * .9 * .8 / (1 + exp((-220000 + 710*298.16) / (8.314*298.16)))
    a, r, ci, gs, n = leaf_response(params, AIR, light)
    assert 1 <= n <= 64
    j = light * 4.6 * .055
    g = 2.205
    if path == "C4":
        gross = min(v, j, .04 * v * ci)
    else:
        gross = min(v*(ci-g)/(ci+51), .25*j*(ci-g)/(ci+2*g), .5*v)
    assert a == pytest.approx(gross - .015*v, abs=1e-10)
    conversion = 8.314 * 298.15 * 1e-6
    surface = 42 - a * 1.37 * 45 * conversion
    assert ci == pytest.approx(surface - a * 1.65 * r * conversion, abs=2e-9)
    hs = 1 - 1000 / (610.8 * exp(17.27 * 25 / 262.3))
    assert gs == pytest.approx(.02 + 9 * max(0., a) * .1 * hs / surface)
    assert r * gs == pytest.approx(100000 / (8.314*298.15))
    if light == 0:
        assert ci > 42 and a < 0 and gs == .02


@pytest.mark.parametrize("path", ["C3", "C4"])
def test_initial_guess_changes_cost_not_final_flux(path):
    leaf = dict(LEAF, pathway=path)
    forcing = dict(AIR, rb_sm=720., vpd_Pa=9200.)
    ref = leaf_response(leaf, forcing, 400.)
    for guess in (0., 5., 20., 39., 1000.):
        out = leaf_response(leaf, forcing, 400., ci_init=guess)
        assert out[:4] == pytest.approx(ref[:4], rel=2e-8, abs=2e-8)
    assert leaf_response(leaf, forcing, 400., ci_init=ref[2])[-1] == 1


def test_intercept_survives_water_stress_and_night():
    for stress, light in [(0., 300.), (.5, 0.)]:
        a, _, ci, g, count = leaf_response(LEAF, dict(AIR, btran=stress), light)
        assert g == LEAF["bb_intercept"] and a <= 0 and ci >= AIR["co2_pa"]
        assert count <= 2


@pytest.mark.parametrize("params, forcing, par, initial", [
    (dict(LEAF, pathway="C5"), AIR, 3, None),
    (dict(LEAF, vcmax25=float("nan")), AIR, 3, None),
    (dict(LEAF, bb_intercept=0.), AIR, 3, None),
    (LEAF, dict(AIR, t_air_K=-1.), 3, None),
    (LEAF, dict(AIR, btran=1.1), 3, None),
    (LEAF, AIR, float("inf"), None),
    (LEAF, AIR, -5, None),
    (LEAF, AIR, 30, -5),
])
def test_invalid_inputs(params, forcing, par, initial):
    with pytest.raises(ValueError):
        leaf_response(params, forcing, par, ci_init=initial)
