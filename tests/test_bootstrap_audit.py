import numpy as np
import pytest

from harness.benchmarks.bootstrap_audit import audit, intervals, statistic

MEAN = {"statistic_name": "mean", "statistic_parameters": {}}


def test_samples_share_exact_resampling_indices():
    x = np.array([[1.0, 2.0, 6.0], [3.0, 2.0, -7.0]])
    panel = np.array([[0, 1, 2], [0, 0, 0], [2, 2, 2], [1, 2, 1]])
    result, value = intervals(x, panel, MEAN, 0.8)
    direct = np.quantile(x[:, panel].mean(axis=-1), [0.1, 0.9], axis=1).T
    np.testing.assert_allclose(value, x.mean(1))
    np.testing.assert_allclose(result["percentile"], direct)
    np.testing.assert_allclose(result["basic"], 2 * value[:, None] - direct[:, ::-1])
    assert all(np.isfinite(v).all() for v in result.values())


def test_constant_discrete_sample_and_inclusive_comparison():
    case = {
        "statistic_name": "upper_tail_rate",
        "statistic_parameters": {"comparison": ">=", "threshold": 2},
    }
    assert statistic(np.array([1, 2, 2, 3]), case) == 0.75
    variants, _ = intervals(np.array([2.0, 2.0, 2.0]), np.array([[0, 1, 2], [2, 0, 1]]), case, 0.95)
    for v in variants.values():
        np.testing.assert_allclose(v, 1.0)


@pytest.mark.parametrize(
    "panel", [[[-1, 1], [0, 0]], [[1, 2], [0, 1]], [[0.0, 1.0], [1.0, 0.0]], [[0, 1]], [[1], [0]]]
)
def test_reject_invalid_indices(panel):
    with pytest.raises(ValueError):
        intervals([1.0, 2.0], panel, MEAN, 0.9)


def _audit(order):
    rng = np.random.default_rng(84)
    x = rng.lognormal(size=(36, 8))
    ref, _ = intervals(x, rng.integers(0, 8, size=(36, 72, 8)), MEAN, 0.9)
    obs = {k: v[:2] for k, v in ref.items()}
    cal = {k: v.reshape(2, 18, 2) for k, v in ref.items()}
    labels = ["strict", "percentile", "basic"]
    keys = [labels[i] for i in order]
    y = np.stack([obs[k] for k in keys])
    z = np.stack([cal[k] for k in keys])
    return audit(
        0.9,
        keys,
        x[:2].mean(1),
        x.reshape(2, -1).mean(1),
        obs,
        cal,
        y,
        z,
        obs["percentile"],
        y.copy(),
        np.repeat(y[:, :, None, :], 2, axis=2),
    )


def test_permutation_and_coverage_conservation():
    a = _audit([0, 1, 2])
    b = _audit([1, 2, 0])
    assert a["failure"] == b["failure"]
    np.testing.assert_allclose(a["scores"][[1, 2, 0]], b["scores"])
    np.testing.assert_allclose(a["cov"] + a["miss_low"] + a["miss_high"], 1.0)
    assert len(a["ablation"]) == 5
    assert sum(row["is_predicted_label"] for row in a["evidence"]) == 3
    assert len(a["evidence"]) == 21
    with pytest.raises(ValueError):
        _audit([0, 1, 1])
