"""Complex slab retrieval, oscillator identification and sample-wise model selection."""

import numpy as np
from scipy.optimize import least_squares


FAMILIES = ("electric_only", "electric_magnetic_dual_resonance", "dual_resonance_plus_substrate_shift")


def retrieve(t, r, lam, thickness):
    """Principal thin-slab branches with nonnegative loss and passive impedance."""
    if (
        np.any(np.asarray(thickness) <= 0)
        or np.any(np.asarray(lam) <= 0)
        or np.any(abs(t) < 1e-12)
        or not (np.isfinite(t).all() and np.isfinite(r).all())
    ):
        raise ValueError("Invalid thickness, wavelength or complex measurements")
    n = np.arccos((1 - r * r + t * t) / (2 * t)) * lam / (2 * np.pi * thickness[:, None])
    n = np.where(n.imag < 0, -n, n)
    z = np.sqrt(((1 + r) ** 2 - t * t) / ((1 - r) ** 2 - t * t))
    return n, z


def response(lam, p):
    """Background, absorption, pole strength, wavelength and fractional linewidth."""
    a, b, A, L, g = p.T
    v = lam[None, :] / L[:, None]
    return (a + 1j * b)[:, None] + A[:, None] / (1 - v * v - 1j * g[:, None] * v)


def fit_poles(lam, spectra):
    rows = []
    for y in spectra:

        def error(p):
            d = response(lam, p[None, :])[0] - y
            return np.r_[d.real, d.imag]

        center = lam[np.argmax(y.imag)]
        fit = least_squares(
            error,
            [1.0, 0.02, 0.2, center, 0.08],
            bounds=([0.1, 0, 1e-5, lam.min() * 0.75, 0.005], [5.0, 0.8, 3.0, lam.max() * 1.25, 0.5]),
            loss="soft_l1",
            f_scale=0.04,
        )
        if not fit.success:
            raise ArithmeticError("Oscillator fit failed")
        rows.append(fit.x)
    return np.array(rows)


def transfer(train, test, pars, substrate):
    """Estimate geometry dependence of pole locations, widths and strengths."""
    count = 5 if substrate else 4
    scale = np.array([25.0, 40.0, 25.0, 20.0, 0.16])[:count]
    center = train[:, :count].mean(axis=0)
    X = (train[:, :count] - center) / scale
    Z = (test[:, :count] - center) / scale
    # Transfer the linewidth in nanometres using the same unit as the resonance.
    pars = pars.copy()
    pars[:, 4] *= pars[:, 3]
    base = pars.mean(axis=0)
    answer = np.tile(base, (len(test), 1))
    for i, ridge in [(2, 2.0), (3, 0.25), (4, 8.0)]:
        # Shared background and regularized slopes to account for scarce geometries.
        if i == 3:
            # Length and dipole coupling dominate wavelength shifts. Shrink width slopes.
            prior = np.array([3.0, -0.3, -2.5, 1.0, 25.0])[:count] * scale
            ridge = 0.006
        else:
            prior = np.zeros(count)
        beta = prior + np.linalg.solve(
            X.T @ X + np.eye(count) * ridge, X.T @ (pars[:, i] - base[i] - X @ prior)
        )
        answer[:, i] = np.maximum(base[i] + Z @ beta, base[i] * 0.2)
    answer[:, 4] /= answer[:, 3]
    return answer


def slab(eps_eff, mu_eff, lam, thickness):
    n_eff = np.sqrt(eps_eff * mu_eff)
    n_eff = np.where(n_eff.imag < 0, -n_eff, n_eff)
    impedance = mu_eff / n_eff
    single = (impedance - 1) / (impedance + 1)
    phase = np.exp(2j * np.pi * n_eff * thickness[:, None] / lam)
    multiple = 1 - (single * phase) ** 2
    t = phase * (1 - single**2) / multiple
    r = single * (1 - phase**2) / multiple
    return t, r, n_eff, impedance


def predict(lam, geometry, poles, indices, test, thickness, family):
    if family not in FAMILIES:
        raise ValueError("Unknown mechanism")
    shifted = family == FAMILIES[2]

    def curve(p):
        params = transfer(geometry[indices], test, p[indices], shifted)
        return response(lam, params)

    eps_eff = curve(poles[0])
    mu_eff = np.ones_like(eps_eff) if family == FAMILIES[0] else curve(poles[1])
    return slab(eps_eff, mu_eff, lam, thickness)


def identify(lam, geometry, thickness, t, r):
    """All fitted pole rows are sample-local. Refit the transfer map within each fold."""
    n, z = retrieve(t, r, lam, thickness)
    poles = fit_poles(lam, n / z), fit_poles(lam, n * z)
    observed = np.stack((t, r))
    ids = np.arange(len(geometry))
    comparison = []
    simulations = []
    for f, name in enumerate(FAMILIES):
        sim = predict(lam, geometry, poles, ids, geometry, thickness, name)
        simulations.append(sim)
        fitted = np.stack(sim[:2])
        cv = np.empty_like(observed)
        for j in ids:
            left = predict(lam, geometry, poles, ids[ids != j], geometry[[j]], thickness[[j]], name)
            cv[:, j, :] = np.stack(left[:2])[:, 0, :]
        phase_error = np.angle(fitted * observed.conj())

        def rms(values):
            return float(np.sqrt(np.mean(abs(values) ** 2)))

        mechanisms = (
            "Electric oscillator with unit permeability",
            "Electric and magnetic oscillators driven by sample geometry",
            "Dual resonance with a substrate-dependent pole displacement",
        )
        comparison.append(
            dict(
                model_name=name,
                calibration_rmse=rms(fitted - observed),
                crossval_rmse=rms(cv - observed),
                phase_consistency_rmse=rms(phase_error),
                num_parameters=(1 if f == 0 else 2) * (5 + 3 * (4 + int(f == 2))),
                mechanism_summary=mechanisms[f],
            )
        )
    best = min(range(len(comparison)), key=lambda j: comparison[j]["crossval_rmse"])
    for j, row in enumerate(comparison):
        row["preferred"] = int(j == best)
    return poles, comparison, simulations[best], FAMILIES[best]


def band(lam, real):
    """Use the first and last negative grid points, or the minimum for an empty band."""
    if (
        len(lam) != len(real)
        or not len(lam)
        or np.any(np.diff(lam) <= 0)
        or not np.isfinite(real).all()
    ):
        raise ValueError("Expected a finite spectrum on an increasing grid")
    neg = np.flatnonzero(real < 0)
    low = int(np.argmin(real))
    start, end = (lam[neg[0]], lam[neg[-1]]) if len(neg) else (lam[low], lam[low])
    return dict(
        negative_band_start_nm=start,
        negative_band_end_nm=end,
        negative_band_center_nm=0.5 * (start + end),
        min_n_real=real[low],
        min_n_real_wavelength_nm=lam[low],
        band_width_nm=end - start,
        negative_fraction_of_grid=len(neg) / len(lam),
    )
