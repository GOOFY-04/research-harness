"""D2Q9 flow past a square with momentum exchange and transverse periodicity."""

import numpy as np
from numba import njit


@njit(inline="always")
def equilibria(f, y, x, r, u, v, omega):
    base = 1.0 - 1.5 * (u * u + v * v)
    j = r * omega / 9
    q = 1.0 - omega
    f[0, y, x] = q * f[0, y, x] + 4 * j * base
    f[1, y, x] = q * f[1, y, x] + j * (base + 3 * u + 4.5 * u * u)
    f[2, y, x] = q * f[2, y, x] + j * (base + 3 * v + 4.5 * v * v)
    f[3, y, x] = q * f[3, y, x] + j * (base - 3 * u + 4.5 * u * u)
    f[4, y, x] = q * f[4, y, x] + j * (base - 3 * v + 4.5 * v * v)
    j *= 0.25
    a = u + v
    b = v - u
    f[5, y, x] = q * f[5, y, x] + j * (base + 3 * a + 4.5 * a * a)
    f[6, y, x] = q * f[6, y, x] + j * (base + 3 * b + 4.5 * b * b)
    f[7, y, x] = q * f[7, y, x] + j * (base - 3 * a + 4.5 * a * a)
    f[8, y, x] = q * f[8, y, x] + j * (base - 3 * b + 4.5 * b * b)


@njit
def evolve(nx, ny, uin, diameter, cx, cy, steps, nu, perturb):
    omega = 1.0 / (0.5 + 3 * nu)
    # Two relaxation times, with the fixed 1/4 bounce-back parameter.
    odd = 1.0 / (0.5 + (1.0 / 4.0) / (3.0 * nu))
    left = cx - diameter // 2
    bottom = cy - diameter // 2
    old = np.zeros((9, ny, nx))
    f = np.empty_like(old)
    u = np.zeros((ny, nx))
    v = np.zeros_like(u)
    forces = np.zeros((steps, 2))
    for y in range(ny):
        for x in range(nx):
            ux = uin
            if left <= x < left + diameter and bottom <= y < bottom + diameter:
                ux = 0.0
            # A localized initial cross flow breaks reflection symmetry without forcing a frequency.
            d2 = ((x - cx - diameter) ** 2 + (y - cy) ** 2) / diameter**2
            equilibria(old, y, x, 1.0, ux, ux * perturb * np.exp(-d2), 1.0)
    for k in range(steps):
        fx = 0.0
        fy = 0.0
        for y in range(ny):
            ym = (y - 1) % ny
            yp = (y + 1) % ny
            for x in range(nx):
                xm = max(0, x - 1)
                xp = min(nx - 1, x + 1)
                a = old[0, y, x]
                e = old[1, y, xm]
                n = old[2, ym, x]
                w = old[3, y, xp]
                s = old[4, yp, x]
                ne = old[5, ym, xm]
                nw = old[6, ym, xp]
                sw = old[7, yp, xp]
                se = old[8, yp, xm]
                f[0, y, x] = a
                if left <= x < left + diameter and bottom <= y < bottom + diameter:
                    # Full-way bounce-back at obstacle nodes.
                    fx += 2 * (e + ne + se - w - nw - sw)
                    fy += 2 * (n + ne + nw - s - sw - se)
                    f[1, y, x], f[3, y, x] = w, e
                    f[2, y, x], f[4, y, x] = s, n
                    f[5, y, x], f[7, y, x] = sw, ne
                    f[6, y, x], f[8, y, x] = se, nw
                    continue
                if x == 0:
                    # Impose the entire inlet equilibrium. Suppress reflected kinetic modes.
                    ux = uin
                    f[1, y, x], f[2, y, x], f[3, y, x], f[4, y, x] = e, n, w, s
                    f[5, y, x], f[6, y, x], f[7, y, x], f[8, y, x] = ne, nw, sw, se
                    equilibria(f, y, x, np.sum(old[:, y, 1]), ux, 0.0, 1.0)
                    if k == steps - 1:
                        u[y, x] = ux
                        v[y, x] = 0.0
                    continue
                if x == nx - 1:
                    # Extrapolate all outgoing populations from the last interior node.
                    for j in range(9):
                        f[j, y, x] = f[j, y, x - 1]
                    if k == steps - 1:
                        u[y, x] = u[y, x - 1]
                        v[y, x] = v[y, x - 1]
                    continue
                rho = a + e + n + w + s + ne + nw + sw + se
                ux = (e + ne + se - w - nw - sw) / rho
                uy = (n + ne + nw - s - sw - se) / rho
                f[1, y, x], f[2, y, x], f[3, y, x], f[4, y, x] = e, n, w, s
                f[5, y, x], f[6, y, x], f[7, y, x], f[8, y, x] = ne, nw, sw, se
                equilibria(f, y, x, rho, ux, uy, omega)
                for i, j, delta in (
                    (1, 3, e - w - 2 * rho * ux / 3),
                    (2, 4, n - s - 2 * rho * uy / 3),
                    (5, 7, ne - sw - rho * (ux + uy) / 6),
                    (6, 8, nw - se - rho * (uy - ux) / 6),
                ):
                    corr = 0.5 * (omega - odd) * delta
                    f[i, y, x] += corr
                    f[j, y, x] -= corr
                if k == steps - 1:
                    u[y, x] = ux
                    v[y, x] = uy
        forces[k, 0] = fx
        forces[k, 1] = fy
        old, f = f, old
    return forces, u, v


def simulate(case, perturb=0.05):
    nx, ny = case["nx"], case["ny"]
    cx, cy = case["square_center"]
    diameter = case["square_size"]
    speed, re = case["uin"], case["re"]
    steps, skip, stride = case["n_steps"], case["warmup_steps"], case["sample_every"]
    if (
        any(type(k) is not int for k in (nx, ny, cx, cy, diameter, steps, skip, stride))
        or min(nx, ny, diameter, stride) <= 0
        or not 0 <= cx < nx
        or not 0 <= cy < ny
        or not 0 <= skip < steps
        or not 0 < speed < 0.2
        or not np.isfinite(re)
        or re <= 0
        or not 0 <= perturb < 0.1
    ):
        raise ValueError("Invalid lattice, flow or sampling parameters")
    viscosity = speed * diameter / re
    forces, u, v = evolve(nx, ny, speed, diameter, cx, cy, steps, viscosity, perturb)
    indices = np.arange(skip, steps, stride)
    coeff = forces[indices] / (0.5 * speed**2 * diameter)
    if not all(np.isfinite(block).all() for block in (forces, u, v)):
        raise ArithmeticError("Non-finite lattice state")
    return indices, coeff, u, v
