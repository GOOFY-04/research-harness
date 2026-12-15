"""Mass-weighted Cartesian normal modes and classical electron transfer."""

import numpy as np


def center(coords, mass):
    return coords - np.average(coords, axis=0, weights=mass)


def align(source, target, mass):
    """Proper rotation applied to centered row-vector coordinates."""
    u, _, vt = np.linalg.svd((source.T * mass) @ target)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return u @ vt


def vibrations(h, weights, rank):
    scaled = h / np.outer(weights, weights)
    if not np.allclose(scaled, scaled.T, atol=1e-9, rtol=1e-10):
        raise ValueError("Expected symmetric Hessian")
    values, modes = np.linalg.eigh(scaled)
    if values[-rank] <= 0 or np.max(np.abs(values[:-rank])) > values[-rank] * 1e-6:
        raise ValueError("Unexpected translational or rotational rank")
    return values[-rank:], modes[:, -rank:]


def modal_response(x, h, mass, rank, frequency_scale):
    """Align each source to its target and return both harmonic responses."""
    x, h, mass = (np.asarray(arr, dtype=float) for arr in (x, h, mass))
    if mass.ndim != 1 or mass.size < 3 or not (mass > 0).all():
        raise ValueError("Expected positive site masses")
    n = len(mass)
    if (
        x.shape != (2, n, 3)
        or h.shape != (2, 3 * n, 3 * n)
        or any(not np.isfinite(arr).all() for arr in (x, h, mass))
    ):
        raise ValueError("Expected two finite coordinate frames and site-ordered Hessians")
    if (
        type(rank) is not int
        or rank != 3 * n - 6
        or not np.isfinite(frequency_scale)
        or frequency_scale <= 0
    ):
        raise ValueError("A nonlinear molecule requires 3N-6 modes and a positive frequency scale")
    w = np.repeat(np.sqrt(mass), 3)
    centered = [center(xi, mass) for xi in x]
    if any(np.linalg.matrix_rank(coords) < 2 for coords in centered):
        raise ValueError("Linear or coincident centers need a different rigid subspace")
    eig = [vibrations(hi, w, rank) for hi in h]
    basis = np.stack([b for k, b in eig])
    force = np.stack([k for k, b in eig])
    aligned = []
    overlap = []
    four = []
    for i in range(2):
        j = 1 - i
        rot = align(centered[j], centered[i], mass)
        shift = (centered[j] @ rot - centered[i]).ravel()
        aligned.append(shift * w)
        four.append(0.5 * shift @ h[i] @ shift)
        cross = basis[i].T @ np.kron(np.eye(len(mass)), rot.T) @ basis[j]
        overlap.append(cross)
    d = np.asarray(aligned)
    q = np.einsum("dsm,ds->dm", basis, d)
    projected = np.einsum("dsm,dm->ds", basis, q)
    contributions = 0.5 * force * q * q
    normal = contributions.sum(axis=1)
    if not np.allclose(four, normal, atol=1e-9, rtol=1e-8):
        raise ArithmeticError("Modal and Cartesian energies must agree")
    modes = np.stack((frequency_scale * np.sqrt(force), q, contributions), axis=-1)
    cross = np.asarray(overlap)
    magnitude = np.abs(cross)
    # cross[d] maps the opposite frame into frame d. For a displacement
    # in frame d use the reverse map, retaining signs until the sum is complete.
    tq = np.abs(np.einsum("dij,dj->di", cross[::-1], q))
    transported = np.stack((tq, 0.5 * force[::-1] * tq * tq), axis=-1)
    arrays = dict(
        aligned_displacement_mw=d,
        vibrational_basis_mw=basis,
        mode_overlap=magnitude,
        projected_displacement_mw=projected,
        transported_mode_projection=transported,
        mode_projection=modes,
    )
    return arrays, np.asarray(four), normal


def dielectric(medium):
    keys = ("shell_0_A", "shell_1_A", "span_A", "eps_fast", "eps_slow")
    if any(not np.isfinite(medium[name]) or medium[name] <= 0 for name in keys):
        raise ValueError("Radii, separation and dielectric constants must be positive")
    if medium["eps_fast"] > medium["eps_slow"]:
        raise ValueError("Expected slow permittivity at least as large as fast permittivity")
    distance = 0.5 / medium["shell_0_A"] + 0.5 / medium["shell_1_A"] - 1 / medium["span_A"]
    if distance < 0:
        raise ValueError("Continuum geometry yields a negative energy")
    return 14.3996454784 * distance * (1 / medium["eps_fast"] - 1 / medium["eps_slow"])


def inner_energy(lam):
    """Use a symmetric geometric mean of the two directional energies."""
    lam = np.asarray(lam, float)
    if lam.shape != (2,) or not np.isfinite(lam).all() or (lam < 0).any():
        raise ValueError("Expected two nonnegative harmonic energies")
    return np.sqrt(lam[0]) * np.sqrt(lam[1])


def rates(drive, total, coupling, temperature):
    """Classical nonadiabatic rate in s^-1 for free energies in eV."""
    if (
        not all(np.isfinite(v) and v > 0 for v in (total, temperature, coupling))
        or not np.isfinite(drive).all()
    ):
        raise ValueError("Expected finite driving energies and positive rate parameters")
    thermal = 8.617333262145e-5 * temperature
    log_pre = (
        np.log(2 * np.pi / 6.582119569e-16)
        + 2 * np.log(coupling)
        - 0.5 * np.log(4 * np.pi * total * thermal)
    )
    log_rate = log_pre - (np.asarray(drive) + total) ** 2 / (4 * total * thermal)
    return np.exp(log_rate), log_rate / np.log(10.0)
