from itertools import product
import pytest


@pytest.fixture
def system():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cvxpy")
    vertices = list(product([-0.2, 0.2], repeat=2))
    # The first two extra transitions require different rounds of enlargement.
    # The other two are an isolated cycle and an inadmissible input.
    states = vertices + [[0.45, 0], [0.8, 0], [0, 1.5], [0, 0.7]]
    controls = [[0.0, 0.0]] * 4 + [[-0.1, 0], [0, 0], [0, 0.75], [0, -0.9]]
    H = np.vstack([np.eye(2), -np.eye(2)]).tolist()
    return dict(
        A=(np.eye(2) * 0.5).tolist(),
        B=np.eye(2).tolist(),
        error_feedback_gain=(-np.eye(2) * 0.1).tolist(),
        scenario_design=dict(tau_bounds=[0.05, 0.94], p_floor=1e-6, p_ceiling=1e7),
        disturbance_scenarios=[[0.02, 0], [0, 0.02], [-0.02, 0], [0, -0.02], [0.001, 0.003]],
        state_polytope={"H": H, "h": [2.0] * 4},
        input_polytope={"H": H, "h": [0.8] * 4},
        terminal_backup={"core_polytope": {"vertices": vertices}},
        terminal_candidate_library={"states": states, "controls": controls},
        horizon=3,
        solver_regularization={"rho_z": 1e-6, "rho_v": 1e-7},
        action_metric=np.eye(2).tolist(),
        numerical_tolerance=2e-5,
    )


def test_scenario_support_and_predecessor_closure(system):
    import numpy as np
    from harness.benchmarks.tube_mpc import design, dynamics, polytope

    cert = design(system)
    A, B, K = dynamics(system)
    P = np.array(cert["error_ellipsoid"]["P"])
    tau = cert["error_ellipsoid"]["tau"]
    assert np.linalg.eigvalsh(P).min() > 0
    for w in system["disturbance_scenarios"]:
        M = np.column_stack([A + B @ K, w])
        bound = np.zeros((3, 3))
        bound[:2, :2] = tau * P
        bound[2, 2] = 1 - tau
        assert np.linalg.eigvalsh(M.T @ P @ M - bound).max() <= 1e-8
    radii = np.sqrt(np.diag(np.linalg.inv(P)))
    np.testing.assert_allclose(cert["support_values"]["input"], np.tile(0.1 * radii, 2))
    H, h = polytope(cert["terminal_polytope"])
    assert np.all(H @ [0.8, 0] <= h + 1e-9)
    assert np.any(H @ [0, 0.7] > h)
    assert np.any(H @ [0, 1.5] > h)


def test_project_and_reject_infeasible_state(system):
    from harness.benchmarks.tube_mpc import make_filter

    solver = make_filter({"system": system})
    assert solver.filter_control([0, 0], [0.1, 0.1]) == pytest.approx([0.1, 0.1], abs=1e-5)
    y = solver.filter_control([0, 0], [1.0, 0])
    assert 0.75 < y[0] < 0.8
    with pytest.raises(ValueError, match="feasible"):
        solver.filter_control([4, 4], [0, 0])


def test_reject_uncertified_roots_and_unstable_dynamics(system):
    from harness.benchmarks.tube_mpc import design

    system["terminal_candidate_library"]["controls"][0] = [2, 0]
    with pytest.raises(ValueError, match="core"):
        design(system)
    system["A"] = [[2.0, 0], [0, 2.0]]
    with pytest.raises(ValueError, match="stable"):
        design(system)
