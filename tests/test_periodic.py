import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from harness.benchmarks.periodic import separate_periods


def sample(period=6.8):
    t = np.sort(np.random.default_rng(42).uniform(0, 95, 78))
    phase = 2 * np.pi * t / 14.25
    primary = 5 + 4 * np.sin(phase) + 3 * np.cos(phase) - 2 * np.sin(2 * phase) + np.cos(2 * phase)
    if period:
        primary += 1.2 * np.sin(2 * np.pi * t / period) - .85 * np.cos(2 * np.pi * t / period)
    tracer = -1 + np.cos(phase) + .7 * np.sin(2 * phase)
    values = np.stack([primary, tracer, 2 * np.sin(phase) + np.cos(2 * phase)])
    return t, values, np.full_like(values, .15)


def test_near_harmonic_recovery_and_time_translation():
    t, y, e = sample()
    fit = separate_periods(t, y, e)
    assert fit.period == pytest.approx(6.8, abs=1e-6)
    assert fit.background_period == pytest.approx(14.25, abs=1e-6)
    assert fit.background == pytest.approx((4, 3, -2, 1), abs=1e-5)
    assert (fit.sine, fit.cosine, fit.offset) == pytest.approx((1.2, -.85, 5.), abs=1e-5)
    future = np.array([160., 195., 241.])
    angle = 2 * np.pi * future / 6.8
    observed = 1.2 * np.sin(angle) - .85 * np.cos(angle)
    np.testing.assert_allclose(fit.forecast(future), observed, atol=1e-5)
    shifted = separate_periods(t[::-1] - 31, y[:, ::-1], e[:, ::-1], equal_weight=True)
    np.testing.assert_allclose(shifted.forecast(future - 31), observed, atol=1e-5)
    with pytest.raises(ValueError, match="finite forecast"):
        fit.forecast([np.nan])


def test_pure_background_does_not_leak_into_forecast():
    t, y, e = sample(None)
    fit = separate_periods(t, y[:2], e[:2], amplitude_prior=.3)
    assert (fit.period, fit.sine, fit.cosine) == (0, 0, 0)
    np.testing.assert_array_equal(fit.forecast([12., 36., 110.]), np.zeros(3))
    assert fit.weighted_rms < 1e-5


def test_rejects_unpaired_and_degenerate_inputs():
    t, y, e = sample()
    for x, signal, noise in (
        (t, y[:, :-1], e), (t[1:], y, e), (t, y, e * 0), (t, y, e * np.inf),
        (t * 0, y, e), (t, y[:1], e[:1]), (t, np.ones_like(y), e),
    ):
        with pytest.raises(ValueError):
            separate_periods(x, signal, noise)
    for settings in ({"min_period": 0}, {"min_background_period": 100}, {"amplitude_prior": np.nan}):
        with pytest.raises(ValueError):
            separate_periods(t, y, e, **settings)
