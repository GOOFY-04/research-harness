"""Reconstruct a periodic free energy surface from an explicit history of bias hills."""

import numpy as np
from scipy.ndimage import map_coordinates, minimum_filter


def nodes(bins, centered=True):
    if type(bins) is not int or bins < 4:
        raise ValueError("At least four grid points required")
    return (np.arange(bins) + (0.5 if centered else 0.0)) * (2 * np.pi / bins) - np.pi


def distance(x, y):
    return (x - y + np.pi) % (2 * np.pi) - np.pi


def gaussian(grid, points, width):
    return np.exp(-0.5 * (distance(grid[:, None], np.asarray(points)[None, :]) / width) ** 2)


def surface(hills, width, factor, bins=72):
    """Input rows are two angular coordinates in radians and the applied height in kJ/mol."""
    h = np.asarray(hills, dtype=float)
    if (
        h.ndim != 2
        or h.shape[1] != 3
        or not len(h)
        or not np.all(np.isfinite(h))
        or np.any(h[:, 2] <= 0)
        or not np.isfinite([width, factor]).all()
        or not width > 0
        or not factor > 1
    ):
        raise ValueError("Invalid well-tempered hill history or bias settings")
    grid = nodes(bins)
    deposited = np.zeros((bins, bins))
    for start in range(0, len(h), 2048):
        x, y, a = h[start : start + 2048].T
        deposited += (gaussian(grid, x, width) * a) @ gaussian(grid, y, width).T
    return (deposited.max() - deposited) * factor / (factor - 1)


def basins(free, spacing_degrees=35.0, limit=5):
    """Prefer lower distinct periodic minima, including across the wrap boundary."""
    if (
        free.ndim != 2
        or free.shape[0] != free.shape[1]
        or not np.isfinite(free).all()
        or not spacing_degrees > 0
        or type(limit) is not int
        or limit < 1
    ):
        raise ValueError("Invalid free energy grid or minimum separation")
    grid = nodes(len(free))
    mask = free == minimum_filter(free, size=3, mode="wrap")
    ids = sorted(zip(*np.where(mask)), key=lambda j: (free[j], j))
    result = []
    for ij in ids:
        loc = grid[list(ij)]
        if all(
            np.linalg.norm(np.degrees(distance(loc, prev))) >= spacing_degrees for prev, dg in result
        ):
            result.append((loc, float(free[ij] - free.min())))
            if len(result) == limit:
                break
    return [(float(np.degrees(x)), float(np.degrees(y)), value) for (x, y), value in result]


def backbone(topology):
    residues = list(topology.residues())
    if len(residues) != 3:
        raise ValueError("Expected a single capped residue")
    a, b, c = [{atom.name: atom.index for atom in r.atoms()} for r in residues]
    return ((a["C"], b["N"], b["CA"], b["C"]), (b["N"], b["CA"], b["C"], c["N"]))


def sample(pdb_path, n_hills, width, factor, peak, frequency, seed, bins=96):
    """Well-tempered dynamics on a periodic grid, using the public OpenMM interface."""
    from openmm import (
        Continuous2DFunction,
        CustomCVForce,
        CustomTorsionForce,
        LangevinMiddleIntegrator,
        Platform,
        unit,
    )
    from openmm.app import ForceField, HBonds, NoCutoff, PDBFile, Simulation

    if (
        not all(type(i) is int and i > 0 for i in (n_hills, frequency, seed))
        or not np.isfinite([width, factor, peak]).all()
        or not width > 0
        or not factor > 1
        or not peak > 0
        or n_hills * frequency + 5000 > 50000000
    ):
        raise ValueError("Check history parameters and the 100 ns simulation budget")
    data = PDBFile(str(pdb_path))
    system = ForceField("amber14/protein.ff14SB.xml").createSystem(
        data.topology, nonbondedMethod=NoCutoff, constraints=HBonds
    )
    bias = CustomCVForce("landscape(phi,psi)")
    ids = backbone(data.topology)
    for name, indices in zip(("phi", "psi"), ids):
        cv = CustomTorsionForce("theta")
        cv.addTorsion(*indices, [])
        bias.addCollectiveVariable(name, cv)
    grid = nodes(bins, False)
    live = np.zeros((bins, bins))

    def args():
        # Tabulated functions use x as their fastest varying coordinate.
        cells = np.pad(live, ((0, 1), (0, 1)), mode="wrap")
        return bins + 1, bins + 1, cells.T.ravel(), -np.pi, np.pi, -np.pi, np.pi

    table = Continuous2DFunction(*args(), True)
    bias.addTabulatedFunction("landscape", table)
    system.addForce(bias)
    integrator = LangevinMiddleIntegrator(300 * unit.kelvin, 2 / unit.picosecond, 2 * unit.femtosecond)
    integrator.setRandomNumberSeed(seed)
    simulation = Simulation(data.topology, system, integrator, Platform.getPlatformByName("Reference"))
    simulation.context.setPositions(data.positions)
    simulation.minimizeEnergy(maxIterations=1000)
    simulation.context.setVelocitiesToTemperature(300 * unit.kelvin, seed + 1)
    simulation.step(5000)
    rt = 300 * 0.00831446261815324
    records = np.zeros((n_hills, 3))
    for i in range(n_hills):
        simulation.step(frequency)
        xy = np.array(bias.getCollectiveVariableValues(simulation.context))
        idx = ((xy + np.pi) * bins / (2 * np.pi))[:, None]
        previous = map_coordinates(live, idx, order=3, mode="grid-wrap")[0]
        amp = peak * np.exp(-previous / ((factor - 1) * rt))
        if not np.isfinite(amp) or amp <= 0:
            raise ArithmeticError("Nonfinite deposition")
        records[i] = *xy, amp
        weights = gaussian(grid, xy, width)
        live += amp * np.outer(weights[:, 0], weights[:, 1])
        table.setFunctionParameters(*args())
        bias.updateParametersInContext(simulation.context)
    return records, ids


def averaged(history, width, factor, frames=16):
    """Average regularly spaced bias snapshots over the second half of each run."""
    if type(frames) is not int or frames < 2:
        raise ValueError("At least two snapshots are required")
    data = np.asarray(history)
    if data.ndim != 3 or not len(data) or data.shape[1] < 2 * frames or data.shape[2] != 3:
        raise ValueError("Expected replicate, hill, and three measurement axes")
    # A hill contributes to every subsequent snapshot. Count these occurrences
    # first so that summation only requires one pass per replicate.
    n = data.shape[1]
    cuts = np.linspace(n // 2, n, frames).astype(int)
    weights = 1.0 - np.searchsorted(cuts, np.arange(n), side="right") / frames
    per = []
    for run in data:
        h = run.astype(float, copy=True)
        h[:, 2] *= weights
        per.append(surface(h, width, factor))
    field = np.mean(per, axis=0)
    return field - field.min()


def replicas(path, settings, seeds):
    """Use independent integrator and velocity seeds within a shared 100 ns cap."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    if (
        not seeds
        or len(seeds) > 4
        or len(set(seeds)) != len(seeds)
        or any(n + 1 in seeds for n in seeds)
        or len(seeds) * (settings["n_hills"] * settings["frequency"] + 5000) > 50000000
    ):
        raise ValueError("Overlapping seeds or excessive total trajectory length")
    with ProcessPoolExecutor(max_workers=len(seeds), mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(sample, path, seed=seed, **settings) for seed in seeds]
        pairs = [job.result() for job in jobs]
    if any(ids != pairs[0][1] for _, ids in pairs):
        raise ValueError("Mismatched torsion definitions")
    return np.stack([h for h, ids in pairs]), pairs[0][1]
