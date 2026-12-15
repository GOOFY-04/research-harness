"""Frozen-determinant water interaction and monomer-response dispersion."""

import numpy as np


def geometry(path, n):
    if n != 3:
        raise ValueError("Expected three atoms per water monomer")
    lines = path.read_text(encoding="utf8").splitlines()
    groups = []
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        if int(lines[i]) != 2 * n:
            raise ValueError("Wrong molecule size")
        atoms = [a.split() for a in lines[i + 2 : i + 2 + 2 * n]]
        if len(atoms) != 2 * n or [a[0] for a in atoms] != ["O", "H", "H"] * 2:
            raise ValueError("Expected two ordered water monomers")
        groups.append(np.array([a[1:4] for a in atoms], dtype=float))
        if groups[-1].shape != (6, 3) or not np.all(np.isfinite(groups[-1])):
            raise ValueError("Invalid XYZ coordinates")
        i += 2 * n + 2
    if not groups:
        raise ValueError("No dimer geometries found")
    return groups


def calendar_basis(name):
    """Remove H diffuse functions and the highest diffuse angular shell on O."""
    from pyscf import gto

    if name.lower() != "jun-cc-pvdz":
        raise ValueError("Expected jun-cc-pVDZ")
    oxygen = gto.basis.load("aug-cc-pvdz", "O")
    i = min(
        (j for j, s in enumerate(oxygen) if s[0] == 2), key=lambda j: min(k[0] for k in oxygen[j][1:])
    )
    if len(oxygen[i]) != 2:
        raise ValueError("Unrecognized diffuse shell")
    return {"H": gto.basis.load("cc-pvdz", "H"), "O": oxygen[:i] + oxygen[i + 1 :]}


def frozen(a, b, s):
    """Closed-shell density of the antisymmetrized product of two determinants."""
    if (
        a.ndim != 2
        or b.ndim != 2
        or not a.size
        or not b.size
        or a.shape[0] != b.shape[0]
        or s.shape != (len(a), len(a))
        or not np.allclose(s, s.T)
        or any(not np.isfinite(t).all() or not np.isrealobj(t) for t in (a, b, s))
    ):
        raise ValueError("Incompatible occupied orbitals or overlap")
    c = np.concatenate((a, b), axis=1)
    metric = c.T @ s @ c
    if np.linalg.eigvalsh(metric)[0] < 1e-9:
        raise ValueError("Nearly dependent occupied orbitals")
    return 2 * c @ np.linalg.solve(metric, c.T)


def fluctuation_energy(integrals, first, second):
    """Uncoupled second-order dispersion from Coulomb integrals and orbital gaps."""
    if (
        first.ndim != 2
        or second.ndim != 2
        or not first.size
        or not second.size
        or integrals.shape != first.shape + second.shape
        or any(not np.isfinite(x).all() or not np.isrealobj(x) for x in (integrals, first, second))
        or (first <= 0).any()
        or (second <= 0).any()
    ):
        raise ValueError("Invalid excitation energies or Coulomb tensor")
    return -4.0 * np.sum(integrals**2 / (first[:, :, None, None] + second[None, None, :, :]))


def dispersion(mol, fragments):
    from pyscf import ao2mo

    (a, r, ea, er), (b, t, eb, et) = fragments
    first = er[None, :] - ea[:, None]
    second = et[None, :] - eb[:, None]
    interaction = ao2mo.general(mol, (a, r, b, t), compact=False).reshape(first.shape + second.shape)
    return fluctuation_energy(interaction, first, second)


def decompose(xyz, name):
    """Return electrostatics, exchange, orbital relaxation and dispersion in kcal/mol."""
    from pyscf import gto, scf, lib

    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape != (6, 3) or not np.isfinite(xyz).all() or len(np.unique(xyz, axis=0)) != 6:
        raise ValueError("Six distinct Cartesian sites are required")
    # Limit PySCF work within this calculation only.
    with lib.with_omp_threads(1):
        return _compute(xyz, name, gto, scf)


def _compute(xyz, name, gto, scf):
    basis = calendar_basis(name)

    def molecule(side=None):
        atoms = [
            (sym if side is None or j // 3 == side else "ghost-" + sym, p)
            for j, (sym, p) in enumerate(zip(["O", "H", "H"] * 2, xyz))
        ]
        return gto.M(atom=atoms, basis=basis, unit="Angstrom", verbose=0, max_memory=1200)

    mol = molecule()

    def hartree_fock(system, guess=None):
        mf = scf.RHF(system)
        mf.conv_tol = 1e-10
        mf.chkfile = None
        mf.kernel(dm0=guess)
        if not mf.converged:
            raise ArithmeticError("Unconverged Hartree-Fock determinant")
        return mf

    monomers = [hartree_fock(molecule(j)) for j in range(2)]
    orbitals = []
    for mf in monomers:
        mask = mf.mo_occ > 0
        orbitals.append(
            (mf.mo_coeff[:, mask], mf.mo_coeff[:, ~mask], mf.mo_energy[mask], mf.mo_energy[~mask])
        )
    da, db = [mf.make_rdm1() for mf in monomers]
    d = frozen(orbitals[0][0], orbitals[1][0], mol.intor_symmetric("int1e_ovlp"))
    full = hartree_fock(mol, d)
    h = full.get_hcore()
    e0 = sum(mf.e_tot for mf in monomers)
    nuclear = mol.energy_nuc() - sum(mf.mol.energy_nuc() for mf in monomers)
    elst = (
        nuclear
        + np.sum(da * (h - monomers[0].get_hcore()))
        + np.sum(db * (h - monomers[1].get_hcore()))
        + np.sum(full.get_j(dm=da) * db)
    )
    unrelaxed = full.energy_tot(dm=d, h1e=h) - e0
    exchange = unrelaxed - elst
    induction = (full.e_tot - e0) - unrelaxed
    disp = dispersion(mol, orbitals)
    return np.array([elst, exchange, induction, disp]) * 627.5094740631
