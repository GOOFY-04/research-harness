import pytest

np = pytest.importorskip("numpy")
from harness.benchmarks.water_dimer import frozen, geometry, fluctuation_energy  # noqa: E402


def test_frozen_subspace_idempotence_and_order():
    gen = np.random.default_rng(2)
    r = gen.normal(size=(8, 8))
    s = r.T @ r + np.eye(8)
    a = gen.normal(size=(8, 2))
    b = gen.normal(size=(8, 3))
    d = frozen(a, b, s)
    np.testing.assert_allclose(d, d.T, atol=1e-10)
    np.testing.assert_allclose(d @ s @ d, 2 * d, atol=1e-10)
    assert np.trace(s @ d) == pytest.approx(10)
    np.testing.assert_allclose(frozen(b, a, s), d, atol=1e-10)
    with pytest.raises(ValueError):
        frozen(a, a, s)


def test_dispersion_reciprocity_and_sign():
    g = np.arange(1.0, 13.0).reshape(2, 2, 1, 3)
    a = np.ones((2, 2))
    b = np.full((1, 3), 2.0)
    forward = fluctuation_energy(g, a, b)
    assert forward == pytest.approx(-4 * np.sum(g * g) / 3)
    assert fluctuation_energy(g.transpose(2, 3, 0, 1), b, a) == pytest.approx(forward)
    assert fluctuation_energy(-g, a, b) == pytest.approx(forward)
    with pytest.raises(ValueError):
        fluctuation_energy(g, -a, b)


def test_multiple_frames_and_missing_coordinates(tmp_path):
    dimer = tmp_path / "xyz"
    frame = "6\nexample\nO 0 0 0\nH 1 0 0\nH 0 1 0\nO 3 0 0\nH 4 0 0\nH 3 1 0\n"
    dimer.write_text(frame + "\n" + frame)
    a, b = geometry(dimer, 3)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (6, 3)
    dimer.write_text(frame.replace("H 4 0 0", "H nan 0 0"))
    with pytest.raises(ValueError):
        geometry(dimer, 3)
    dimer.write_text(frame.rsplit("H", 1)[0])
    with pytest.raises(ValueError):
        geometry(dimer, 3)
