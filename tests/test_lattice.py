import pytest

np = pytest.importorskip("numpy")
from harness.benchmarks.lattice import simulate


PARAMETERS = {
    "boundary_condition": "periodic", "update_scheme": "random_sequential",
    "initial_condition": "fully_active_for_each_trajectory", "state_space": [0, 1],
    "dt": .25, "left_neighbor_weight": 1., "right_neighbor_weight": .4,
    "site_parity_scale": {"even": 1.2, "odd": .7},
}
PROTOCOL = {"system_sizes": [5, 10], "lambda_scan": [0., 1.3, 2.1], "n_seeds": 7,
            "t_max": 26, "seed": 12345}


def scalar_run(length, rng, rate):
    sites = [1] * length
    density = []
    for t in range(PROTOCOL["t_max"]):
        order = rng.integers(0, length, length)
        outcomes = rng.random(length)
        for i, u in zip(order, outcomes):
            if sites[i]:
                sites[i] = int(u < .75)
            else:
                power = sites[i-1] + .4*sites[(i+1) % length]
                sites[i] = int(u < min(1., rate*.25*(1.2 if i%2 == 0 else .7)*power))
        density.append(sum(sites)/length)
    return density


@pytest.mark.parametrize("paired", [True, False])
def test_independent_streams_match_scalar_random_sequential_visits(paired):
    result = simulate(PROTOCOL, PARAMETERS, paired=paired, independent_streams=True)
    assert result.shape == (2, 3, 7, 26)
    for i, size_rng in enumerate(np.random.SeedSequence(PROTOCOL["seed"]).spawn(2)):
        streams = size_rng.spawn(7 if paired else 21)
        for j, rate in enumerate(PROTOCOL["lambda_scan"]):
            for k in range(7):
                rng = np.random.default_rng(streams[k if paired else j*7+k])
                np.testing.assert_array_equal(result[i,j,k], scalar_run(PROTOCOL["system_sizes"][i], rng, rate))


def test_absorbing_state_and_order_preserving_pairing():
    data = simulate({**PROTOCOL, "lambda_scan": [0., .5, 1.]}, PARAMETERS, paired=True)
    assert np.all(np.diff(data,axis=1) >= 0)
    assert np.all(np.diff(data[:,0],axis=-1) <= 0)
    assert np.all(np.diff((data>0).astype(int),axis=-1) <= 0)
    assert np.any(data[:,0,:,-1]==0)


def test_incompatible_update_laws_and_grids_fail():
    for key, invalid in (("dt", 0.), ("dt", 1.1), ("left_neighbor_weight", -1.),
                         ("update_scheme", "synchronous"), ("boundary_condition", "open")):
        with pytest.raises(ValueError):
            simulate(PROTOCOL, {**PARAMETERS, key: invalid})
    for key, invalid in (("system_sizes", [2.5]), ("t_max", True), ("system_sizes", [7, 7]),
                         ("lambda_scan", [2., 1.5]), ("lambda_scan", [np.nan])):
        with pytest.raises(ValueError):
            simulate({**PROTOCOL, key: invalid}, PARAMETERS)
