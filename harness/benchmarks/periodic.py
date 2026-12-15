"""Separate a sinusoid from a periodic background in irregular multi-channel observations."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.signal import find_peaks


@dataclass(frozen=True)
class PeriodicFit:
    """Sine and cosine coefficients use the supplied time origin and time units."""

    period: float
    sine: float
    cosine: float
    background_period: float
    background: tuple[float, float, float, float]
    offset: float
    improvement: float
    weighted_rms: float

    def forecast(self, times):
        """Return only the recovered foreground at the requested times."""
        times = np.asarray(times, dtype=float)
        if not np.isfinite(times).all():
            raise ValueError("Expected finite forecast times")
        if not self.period:
            return np.zeros_like(times)
        phase = 2 * np.pi * times / self.period
        return self.sine * np.sin(phase) + self.cosine * np.cos(phase)


def _pair(times, frequency):
    phase = 2 * np.pi * times * frequency
    return np.column_stack((np.sin(phase), np.cos(phase)))


def _linear(values, errors, design):
    observed = values / errors
    matrix = design / errors[:, None]
    params = np.linalg.lstsq(matrix, observed, rcond=None)[0]
    return params, observed - matrix @ params


def _period_search(residual, low, high, spacing, count):
    """Locate and refine multiple frequency minima to retain sampling aliases."""
    def loss(frequency):
        r = residual(frequency)
        return r @ r

    grid = np.linspace(low, high, int(np.ceil((high - low) / spacing)) + 1)
    cost = np.asarray([loss(f) for f in grid])
    troughs, _ = find_peaks(-cost)
    # Include boundary intervals when the best period falls near a search limit.
    troughs = np.unique(np.r_[troughs, np.argmin(cost)])
    candidates = []
    for i in troughs[np.argsort(cost[troughs])[:count]]:
        bounds = (grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)])
        trial = minimize_scalar(loss, method="bounded", bounds=bounds, options={"xatol": 1e-13})
        if trial.success:
            candidates.append((trial.fun, trial.x))
    if not candidates:
        raise ValueError("Frequency search failed to converge")
    return sorted(candidates)


def separate_periods(times, values, errors, *, min_period=2., min_background_period=4.,
                     amplitude_prior=None, equal_weight=False):
    """Fit one primary series and one or more tracers, with shape (channels, samples).

    Background channels share a frequency and have their own intercept, phase,
    amplitude and first harmonic. Only the primary series has the extra sinusoid.
    Pass times relative to the desired coefficient epoch. Search up to one full
    observation span. The presence rule is a heuristic scan penalty, not a p-value.

    amplitude_prior sets a soft scale for foreground coefficients as a fraction
    of the primary standard deviation during frequency selection. equal_weight
    replaces per-epoch uncertainties with their median within each channel.
    """
    t, y, e = (np.asarray(a, dtype=float) for a in (times, values, errors))
    if (t.ndim != 1 or y.ndim != 2 or y.shape != e.shape or y.shape[0] < 2
            or y.shape[1] != len(t) or len(np.unique(t)) < 9):
        raise ValueError("Expected aligned series with at least nine distinct observation times")
    if not all(np.isfinite(a).all() for a in (t, y, e)) or np.any(e <= 0):
        raise ValueError("Expected finite samples and positive uncertainties")
    span = np.ptp(t)
    if not all(0 < limit < span for limit in (min_period, min_background_period)):
        raise ValueError("Minimum periods must be positive and shorter than the observation span")
    if amplitude_prior is not None and not 0 < amplitude_prior < np.inf:
        raise ValueError("Expected a positive finite amplitude prior")
    if not np.any(np.ptp(y[1:], axis=1)) or not np.ptp(y[0]):
        raise ValueError("Constant channels cannot identify both components")
    if equal_weight:
        e = np.broadcast_to(np.median(e, axis=1, keepdims=True), e.shape)

    def background(fb):
        return np.column_stack((np.ones_like(t), _pair(t, fb), _pair(t, 2 * fb)))

    def tracers(fb):
        design = background(fb)
        return np.concatenate([_linear(a, b, design)[1] for a, b in zip(y[1:], e[1:])])

    def primary(fb, fa=None):
        design = background(fb)
        if fa is not None:
            design = np.column_stack((design, _pair(t, fa)))
        return _linear(y[0], e[0], design)

    low = 1 / span
    _, fb = _period_search(tracers, low, 1 / min_background_period, low / 16, 4)[0]
    noise = np.sqrt(np.mean(tracers(fb).reshape(len(y) - 1, -1) ** 2, axis=1))
    scales = np.maximum(1., noise)[:, None]
    width = np.std(y[0])

    def objective(f):
        coeff, residual = primary(*f)
        proxy = tracers(f[0]).reshape(len(y) - 1, -1) / scales
        stacked = [proxy.ravel(), residual]
        if amplitude_prior is not None:
            stacked.extend((coeff[1:5] / width, coeff[5:] / (amplitude_prior * width)))
        return np.concatenate(stacked)

    def refine(*frequencies):
        start = np.asarray(frequencies)
        limits = np.asarray([1 / min_background_period, 1 / min_period][:len(start)])
        bounds = (np.maximum(low, start - .35 / span), np.minimum(limits, start + .35 / span))
        result = least_squares(objective, start, bounds=bounds, xtol=1e-12, ftol=1e-12, gtol=1e-10)
        return result

    quiet = refine(fb)
    if not quiet.success:
        raise ValueError("Background frequency fit failed to converge")
    threshold = 3 * np.log(len(t)) + 2 * np.log(span / min_period) + 2
    # A nonnegative alternative cost cannot improve on the null by more
    # than its entire cost. Avoid optimizing an unidentified frequency.
    gain = 0.
    if 2 * quiet.cost > threshold:
        candidates = _period_search(lambda fa: primary(fb, fa)[1], low, 1 / min_period, low / 20, 10)
        fits = (refine(fb, fa) for _, fa in candidates[:5])
        best = min((r for r in fits if r.success), key=lambda item: item.cost, default=None)
        if best is None:
            raise ValueError("No joint frequency fit converged")
        gain = float(2 * (quiet.cost - best.cost))
    if gain > threshold:
        fb, fa = best.x
        coeff, residual = primary(fb, fa)
        period = float(1 / fa)
        sine, cosine = map(float, coeff[5:])
    else:
        fb, = quiet.x
        coeff, residual = primary(fb)
        period = sine = cosine = 0.
    return PeriodicFit(period, sine, cosine, float(1 / fb), tuple(map(float, coeff[1:5])),
                       float(coeff[0]), gain, float(np.sqrt(np.mean(residual ** 2))))
