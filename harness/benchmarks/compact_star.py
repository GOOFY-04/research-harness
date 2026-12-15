"""Reconstruct a cold Fermi gas sequence in Chandrasekhar variables.

Solve for phi = sqrt(1+x**2)/sqrt(1+xc**2), with x the dimensionless Fermi
momentum and a = 1/sqrt(1+xc**2). Allow the effective mass and length scales
to be inferred jointly. No profile information outside the supplied data.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator, RectBivariateSpline
from scipy.optimize import least_squares


def _structure(a, grid, surface=1e-4):
    center = (1.0 - a*a)**1.5

    def rhs(r, state):
        phi, mass = state
        density = max(phi*phi - a*a, 0.0)**1.5
        return [-mass / (r*r), r*r*density]

    def edge(r, state):
        return state[0] - a*np.hypot(1.0, surface)

    edge.direction = -1
    edge.terminal = True
    start = 1e-6
    y0 = [1 - center*start**2/6, center*start**3/3]
    sol = solve_ivp(rhs, (start, 16.), y0, events=edge, dense_output=True,
                    method="DOP853", rtol=2e-10, atol=2e-12, max_step=.1)
    if sol.status != 1:
        raise RuntimeError("Surface not reached")
    radius = sol.t_events[0][0]
    phi, enclosed = sol.sol(np.maximum(start, grid*radius))
    density = np.maximum(0., phi**2 - a**2)**1.5/center
    mass = sol.y_events[0][0, 1]
    return mass, a*radius, density, enclosed/mass


class ColdSequence:
    """Zero-temperature spherical equilibria, tabulated by mass / limiting mass."""

    def __init__(self, surface=1e-4, nodes=128):
        if (not np.isfinite(surface) or not 0 < surface < .1
                or type(nodes) is not int or nodes < 16):
            raise ValueError("Invalid grid or surface threshold")
        grid = np.linspace(0., 1., 201)
        stars = [_structure(a, grid, surface) for a in 1/np.hypot(1, np.geomspace(.18, 250., nodes))]
        mass, radius, density, enclosed = map(np.asarray, zip(*stars))
        self.limiting_mass = _structure(0., grid, surface)[0]
        x = mass / self.limiting_mass
        if not (np.all(np.diff(x) > 0) and np.all(np.diff(radius) < 0)):
            raise ArithmeticError("Sequence leaves the stable branch")
        self.bounds = (x[0], x[-1])
        self.radius = PchipInterpolator(x, radius, extrapolate=False)
        self.density = RectBivariateSpline(x, grid, density)
        self.enclosed = RectBivariateSpline(x, grid, enclosed)

    def predict(self, fraction, radius_fraction):
        """Evaluate central-normalized density and cumulative mass at broadcast locations."""
        m, r = np.broadcast_arrays(fraction, radius_fraction)
        if not np.all((m >= self.bounds[0]) & (m <= self.bounds[1]) & (r >= 0.) & (r <= 1.)):
            raise ValueError("Profile locations are outside the tabulated branch")
        density, enclosed = (np.clip(f.ev(m, r), 0., 1.) for f in (self.density, self.enclosed))
        return np.where(r == 0, 1., density), np.where(r == 0, 0., np.where(r == 1, 1., enclosed))

    def radius_at(self, masses, limit, scale):
        """Return radii in the units of the fitted length scale."""
        if not np.isfinite([limit, scale]).all() or limit <= 0 or scale <= 0:
            raise ValueError("Expected positive finite mass and length scales")
        values = self.radius(np.asarray(masses, dtype=float) / limit)
        if not np.all(np.isfinite(values)):
            raise ValueError("Requested masses are outside the tabulated branch")
        return values * scale

    def fit(self, observations, fragments, minimum_limit, weight=1.):
        """Return the limiting mass, length scale and weighted residual vector.

        Observations have columns M, R, sigma_M, sigma_R. Fragment columns are
        M, r/R, rho/rho_c, m/M and the last two channels' standard errors.
        Missing profile measurements use NaN. Weight multiplies the standardized
        profile residuals. Use one for independent Gaussian measurement errors.
        """
        observations = np.asarray(observations, dtype=float)
        fragments = np.asarray(fragments, dtype=float)
        if (observations.ndim != 2 or observations.shape[1] != 4 or len(observations) < 2
                or fragments.ndim != 2 or fragments.shape[1] != 6 or not len(fragments)
                or not np.isfinite(minimum_limit) or minimum_limit <= 0):
            raise ValueError("Expected a mass-radius table, profile fragments and positive mass bound")
        m, r, sm, sr = observations.T
        target, x, density, enclosed, sd, se = fragments.T
        if (not np.isfinite(observations).all() or not np.all(sm > 0) or not np.all(sr > 0)
                or not np.all(m > 0) or not np.all(r > 0) or not np.all(sd > 0) or not np.all(se > 0)
                or not np.all(target > 0) or not np.all((x >= 0) & (x <= 1))
                or not np.isfinite([target, x, sd, se]).all() or np.isinf([density, enclosed]).any()
                or not np.isfinite(weight) or weight < 0):
            raise ValueError("Expected positive scales and finite observations except missing profiles")
        keep_d, keep_e = np.isfinite(density), np.isfinite(enclosed)
        lower = np.nextafter(max(minimum_limit, np.max(target)) / self.bounds[1], np.inf)
        upper = np.nextafter(np.min(target) / self.bounds[0], -np.inf)
        if lower >= upper:
            raise ValueError("Profile masses span more than the tabulated branch")

        def loss(p):
            limit, scale = p[:2]
            fraction = p[2:]
            d, e = self.predict(target/limit, x)
            return np.concatenate([
                (limit*fraction - m)/sm, (self.radius(fraction)*scale - r)/sr,
                weight*((d-density)/sd)[keep_d], weight*((e-enclosed)/se)[keep_e],
            ])

        initial = min(max(1.43, lower*1.04), (lower+upper)*.5)
        frac = np.clip(m/initial, *self.bounds)
        guess = np.r_[initial, np.median(r/self.radius(frac)), frac]
        bounds = (np.r_[lower, 0., np.full(m.size, self.bounds[0])],
                  np.r_[upper, np.inf, np.full(m.size, self.bounds[1])])
        fit = least_squares(loss, guess, bounds=bounds, x_scale="jac", ftol=1e-11, xtol=1e-11)
        if not fit.success:
            raise RuntimeError(fit.message)
        return fit.x[0], fit.x[1], fit.fun
