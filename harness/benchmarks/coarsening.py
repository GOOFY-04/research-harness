"""Periodic checkerboard Glauber dynamics and radial structure measurements."""

from numbers import Real

import numpy as np


def _spins(grid):
    field = np.asarray(grid)
    if (field.ndim != 2 or field.shape[0] != field.shape[1] or len(field) < 2
            or len(field) % 2 or field.dtype.kind not in "iuf" or not np.isin(field, [-1, 1]).all()):
        raise ValueError("Expected a nonempty square lattice of even side and spins ±1")
    return field.astype(np.int8)


def evolve(grid, temperature, seed, events):
    """Yield (sweep, copy of field) after updating each parity once per sweep.

    A fixed seed gives the same trajectory regardless of requested snapshots.
    Within each parity, the independent draws follow row-major site order.
    """
    spins = _spins(grid).ravel()
    if (isinstance(temperature, bool) or not isinstance(temperature, Real)
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("Expected a finite positive temperature")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    steps = tuple(events)
    if not steps or any(isinstance(t, bool) or not isinstance(t, Real) or not np.isfinite(t)
                        or int(t) != t or t < 1 for t in steps):
        raise ValueError("Expected positive whole sweeps")
    events = set(map(int, steps))
    size = len(grid)
    ids = np.arange(size**2).reshape(size, size)
    parity = np.indices(ids.shape).sum(axis=0) % 2
    neighbors = np.stack([np.roll(ids, d, ax) for ax in (0, 1) for d in (-1, 1)], axis=-1)
    masks = [(ids[parity == p], neighbors[parity == p].T.copy()) for p in (0, 1)]
    rng = np.random.default_rng(seed)
    # The exchange constant is one. A flip costs twice the spin times its local field.
    with np.errstate(over="ignore"):
        lookup = 1 / (1 + np.exp(2 * np.arange(-4, 5) / float(temperature)))
    for step in range(1, max(events) + 1):
        for at, adjacent in masks:
            a, b, c, d = adjacent
            field = spins[a] + spins[b] + spins[c] + spins[d]
            flip = rng.random(at.size) < lookup[4 + spins[at] * field]
            spins[at[flip]] *= -1
        if step in events:
            yield step, spins.reshape(size, size).copy()


class RadialStatistics:
    """Measure correlations, isotropic power and the fraction of unlike bonds.

    Rounding Euclidean radii to the nearest lattice unit defines the shells.
    Power includes the zero mode. The correlation removes this mode and has
    unit height at zero separation, except that a uniform field has zero
    variance and is assigned a zero connected correlation at all radii.
    """

    def __init__(self, size):
        if not isinstance(size, (int, np.integer)) or size < 2 or size % 2:
            raise ValueError("Expected an even lattice size")
        self.size = int(size)
        modes = np.fft.fftfreq(size) * size
        self.wavenumber = (2 * np.pi / size) * np.arange(size)
        self._bins = np.rint(np.hypot(modes[:, None], modes[None, :])).astype(int).ravel()
        self.counts = np.bincount(self._bins, minlength=size)

    def _mean(self, field):
        totals = np.bincount(self._bins, weights=field.ravel(), minlength=self.size)
        return totals / np.maximum(self.counts, 1)

    def measure(self, grid):
        """Return interface density, normalized connected correlation and power."""
        field = _spins(grid)
        if len(field) != self.size:
            raise ValueError("Field dimensions differ from the configured shell grid")
        interface = 0.5 * sum(np.mean(field != np.roll(field, 1, ax)) for ax in (0, 1))
        power = abs(np.fft.fft2(field))**2 / field.size
        spectrum = self._mean(power)
        power[0, 0] = 0
        correlation = self._mean(np.fft.ifft2(power).real)[:self.size // 2]
        if interface and correlation[0] > 0:
            correlation /= correlation[0]
        else:
            correlation.fill(0)
        return float(interface), correlation, spectrum
