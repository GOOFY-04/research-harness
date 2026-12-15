import numpy as np
import pytest

from harness.benchmarks.electron_transfer import align, dielectric, inner_energy, modal_response, rates


def _molecule():
    # Build two independent Hessians from bond-stretching spring energies.
    sites = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.02, 0.05, -0.03], [0.94, 0.01, -0.02], [0.1, 1.02, 0.01], [0.0, 0.0, 1.06]],
        ]
    )
    masses = np.array([11.0, 13.0, 15.0, 1.0])
    hessians = []
    for frame, x in enumerate(sites):
        h = np.zeros((12, 12))
        for j in range(4):
            for i in range(j):
                v = np.zeros_like(x)
                v[i] = x[i] - x[j]
                v[j] = -v[i]
                h += (1 + i + j**2 + frame) * np.outer(v.ravel(), v.ravel())
        hessians.append(h)
    return sites, np.array(hessians), masses


def test_different_body_frames_and_site_permutation_preserve_modal_energies():
    x, h, mass = _molecule()
    initial, cart, modes = modal_response(x, h, mass, 6, 521.47)
    np.testing.assert_allclose(cart, modes, atol=1e-11)
    rot = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    block = np.kron(np.eye(4), rot)
    x[1] = x[1] @ rot + np.array([9.0, -2.0, 1.0])
    h[1] = block.T @ h[1] @ block
    order = [1, 3, 0, 2]
    indices = (3 * np.array(order)[:, None] + np.arange(3)).ravel()
    result, again, _ = modal_response(x[:, order], h[:, indices][:, :, indices], mass[order], 6, 521.47)
    np.testing.assert_allclose(cart, again, atol=1e-11)
    for k in ("mode_overlap", "mode_projection", "transported_mode_projection"):
        np.testing.assert_allclose(np.abs(initial[k]), np.abs(result[k]), atol=1e-9)
    np.testing.assert_allclose(result["mode_overlap"][0], result["mode_overlap"][1].T, atol=1e-11)
    np.testing.assert_allclose(
        result["mode_projection"][::-1, :, 2],
        result["transported_mode_projection"][:, :, 1],
        atol=1e-10,
    )


def test_proper_rotation_and_no_harmonic_energy_for_translations():
    x, h, mass = _molecule()
    assert np.linalg.det(align(x[0], -x[0], mass)) == pytest.approx(1.0)
    x[1] = x[0] + [0.7, 0.3, 0.9]
    _, four, normal = modal_response(x, h, mass, 6, 521.0)
    np.testing.assert_allclose(four, 0.0, atol=1e-24)
    np.testing.assert_allclose(normal, 0.0, atol=1e-24)


def test_inverted_region_and_log_domain_underflow():
    k, logk = rates(np.array([-1.0, -1.2, -0.8, -500.0]), 1.0, 0.002, 300.0)
    assert k[0] > k[1] and k[1] == pytest.approx(k[2])
    assert np.isfinite(logk).all() and k[-1] == 0.0
    np.testing.assert_allclose(np.log10(k[:-1]), logk[:-1])
    assert inner_energy([1, 4]) == 2
    with pytest.raises(ValueError):
        inner_energy([1, -1])
    with pytest.raises(ValueError):
        rates(0.0, 0.0, 0.1, 300.0)
    parameters = dict(shell_0_A=2.0, shell_1_A=2.0, span_A=7.0, eps_slow=2.0, eps_fast=2.0)
    assert dielectric(parameters) == 0.0
    with pytest.raises(ValueError):
        dielectric(parameters | {"eps_fast": 3.0})


def test_reject_broken_symmetry_and_unmodelled_rank():
    x, h, mass = _molecule()
    for modified in (np.zeros_like(h), h + np.eye(12)):
        with pytest.raises(ValueError):
            modal_response(x, modified, mass, 6, 1.0)
    h[0, 1, 2] += 1.0
    with pytest.raises(ValueError, match="symmetric"):
        modal_response(x, h, mass, 6, 1.0)
    with pytest.raises(ValueError, match="masses"):
        modal_response(x, h, -mass, 6, 1.0)
