import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from harness.benchmarks.surface_fit import Surface, fit, refine  # noqa: E402


def _truth():
    coefficients = np.zeros(22)
    coefficients[[0, 3, 5, 9, 16, 21]] = [.09, 1.5, -2.25, 1., .66, .06]
    conditions = np.array([[.6, -.25, np.log(.26), np.log(.18), .0]])
    return Surface([.1, -.2], np.array([[.8, -.6], [.6, .8]]), conditions, coefficients)


def observations():
    model = _truth()
    gen = np.random.default_rng(125)
    rows = []
    for channel in range(3):
        table = []
        for i, pos in enumerate(gen.uniform(-.7, 1.75, size=(75, 2))):
            e, g, h = model.evaluate(pos)
            outputs = [[e], -g, h[np.triu_indices(2)]][channel]
            table.append([i, *pos, *outputs, .0005])
        rows.append(np.array(table))
    return model, rows


@pytest.mark.parametrize("p", [[0., 0.], [.57, .1], [.87, -.08], [-.25, 1.1]])
def test_potential_is_conservative_and_hessian_matches_differenced_gradient(p):
    model = _truth()
    _, grad, hess = model.evaluate(p)
    np.testing.assert_allclose(model.evaluate(p, gradient_only=True), grad)
    np.testing.assert_allclose(hess, hess.T, atol=1e-12)
    for j, step in enumerate(1.e-5 * np.eye(2)):
        a, b, _ = model.evaluate(p + step)
        c, d, _ = model.evaluate(p - step)
        np.testing.assert_allclose((a - c) / 2.e-5, grad[j], atol=1e-7)
        np.testing.assert_allclose((b - d) / 2.e-5, hess[:, j], atol=1e-7)


@pytest.mark.parametrize("solver", [fit, refine])
def test_joint_fit_recovers_unseen_derivatives_and_omits_entire_groups(solver):
    truth, rows = observations()
    loc, w, errors = solver(rows, truth.point, truth.rot, fold=2)
    assert np.max(abs(errors)) < 1e-5
    fitted = Surface(truth.point, truth.rot, loc, w)
    for a, b in zip(truth.evaluate([.7, .2]), fitted.evaluate([.7, .2])):
        np.testing.assert_allclose(a, b, atol=1e-5)
    for arr in rows:
        arr[2::5, 3:-1] += 40.
    loc2, w2, _ = solver(rows, truth.point, truth.rot, fold=2)
    np.testing.assert_allclose(w, w2)
    np.testing.assert_allclose(loc, loc2)


def test_polynomial_only_fit_has_no_local_terms():
    truth, rows = observations()
    loc, w, err = fit(rows, truth.point, truth.rot, count=0)
    assert len(loc) == 0 and len(w) == 21 and np.linalg.norm(err) > 0
    assert np.isfinite(Surface(truth.point, truth.rot, loc, w).evaluate([.1, .2])[0])


@pytest.mark.parametrize("failure", ["rank", "noise", "frame", "fold", "nonfinite", "count"])
def test_reject_invalid_joint_observations(failure):
    truth, rows = observations()
    opts = {}
    if failure == "rank":
        for r in rows:
            r[:, 1:3] = 0
    elif failure == "noise":
        rows[1][0, -1] = 0.
    elif failure == "frame":
        truth.rot[0, 0] *= 2
    elif failure == "fold":
        opts["fold"] = 5
    elif failure == "count":
        opts["count"] = True
    else:
        rows[2][0, 1] = np.nan
    with pytest.raises(ValueError):
        fit(rows, truth.point, truth.rot, **opts)
