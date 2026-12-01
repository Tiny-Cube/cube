"""Neutral closed-shell dimer in a finite, frozen point-charge environment."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import __version__, gto, lib, qmmm
from pyscf.data.nist import HARTREE2EV
from scipy.linalg import block_diag


def xyz(path):
    lines = Path(path).read_text().splitlines()
    rows = [s.split() for s in lines[2:] if s.strip()]
    if not rows or len(rows) != int(lines[0]) or any(len(r) != 4 for r in rows):
        raise ValueError(f"Expected one complete XYZ frame in {path}")
    atoms = [(r[0], tuple(map(float, r[1:]))) for r in rows]
    if not np.isfinite([point for _, point in atoms]).all():
        raise ValueError("Nonfinite XYZ coordinates")
    return atoms


def run_scf(atoms, charges, args, qm_charge=0):
    mol = gto.M(atom=atoms, unit="Angstrom", basis=args.basis,
                charge=qm_charge, spin=0, cart=False, verbose=0)
    mf = mol.RHF() if args.xc.lower() == "hf" else mol.RKS(xc=args.xc)
    if hasattr(mf, "grids"):
        mf.grids.level = 3
    if len(charges):
        delta = mol.atom_coords(unit="Angstrom")[:, None] - charges[:, :3]
        if np.min(np.linalg.norm(delta, axis=2)) < 1.e-6:
            raise ValueError("Point charge coincides with a QM nucleus")
        mf = qmmm.mm_charge(mf, charges[:, :3], charges[:, 3], unit="Angstrom")
    mf.conv_tol = 1.e-10
    mf.max_cycle = 100
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF failed to converge")
    return mf


def frontier(mf, occupied, width):
    ids = np.flatnonzero(mf.mo_occ == (2 if occupied else 0))
    if len(ids) < width:
        raise ValueError("Too few orbitals in the requested sector")
    keep = ids[-width:] if occupied else ids[:width]
    coeff = mf.mo_coeff[:, keep].copy()
    anchor = np.argmax(np.abs(coeff), axis=0)
    coeff *= np.sign(coeff[anchor, np.arange(width)])
    levels = mf.mo_energy * HARTREE2EV
    other = np.setdiff1d(ids, keep)
    gap = np.min(np.abs(levels[keep, None] - levels[other])) if len(other) else None
    return coeff, {"mo_1based": (keep+1).tolist(), "energies_ev": levels[keep].tolist(),
                   "gap_to_other_same_sector_ev": gap}


def project(a, b, ab, occupied, width, spectator_aos=0):
    ca, info_a = frontier(a, occupied, width)
    cb, info_b = frontier(b, occupied, width)
    c = block_diag(ca, cb)   # AB atoms and AOs are in A-then-B order
    if spectator_aos:          # explicit Na is last and outside the ring subspace
        c = np.pad(c, ((0, spectator_aos), (0, 0)))
    s = ab.get_ovlp()
    metric = c.T @ s @ c
    eig, vec = np.linalg.eigh(metric)
    if eig[0] <= 1.e-8 * eig[-1]:
        raise ValueError("Linearly dependent fragment subspace")
    x = (vec / np.sqrt(eig)) @ vec.T
    f = ab.get_fock(dm=ab.make_rdm1())
    h = c.T @ f @ c
    u = c.T @ s @ ab.mo_coeff
    residual = np.max(np.abs(h - (u * ab.mo_energy) @ u.T))
    if residual > 1.e-6:
        raise RuntimeError("Dimer MO projection disagrees with the converged Fock")
    heff = (x @ h @ x) * HARTREE2EV
    j = heff[:width, width:] * 1000
    ids = np.flatnonzero(ab.mo_occ == (2 if occupied else 0))
    window = ids[-2*width:] if occupied else ids[:2*width]
    coverage = np.sum((x @ u[:, window])**2) / (2*width)
    site_a = np.trace(heff[:width, :width]) / width
    site_b = np.trace(heff[width:, width:]) / width
    result = {"A": info_a, "B": info_b, "overlap": metric.tolist(),
            "effective_H_ev": heff.tolist(), "J_meV": j.tolist(),
            "singular_values_meV": np.linalg.svd(j, compute_uv=False).tolist(),
            "mean_site_B_minus_A_eV": float(site_b - site_a),
            "frontier_window_fraction": float(coverage),
            "projection_residual_hartree": float(residual)}
    if spectator_aos:
        lam, z = np.linalg.eigh(s)
        orth_mos = (z * np.sqrt(lam)) @ z.T @ ab.mo_coeff
        na_weights = np.sum(orth_mos[-spectator_aos:]**2, axis=0)
        result["complex_frontier_Na_weights"] = na_weights[window].tolist()
        result["Na_lowdin_charge_e"] = float(11 - na_weights @ ab.mo_occ)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("A", type=Path)
    parser.add_argument("B", type=Path)
    parser.add_argument("--charges", type=Path, help="x y z q in Angstrom and e")
    parser.add_argument("--basis", default="6-31g(d)")
    parser.add_argument("--xc", default="b3lyp")
    parser.add_argument("--width", type=int, default=2)
    parser.add_argument("--qm-na", action="store_true",
                        help="use explicit Na+ in AB, same fragment reference")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.width < 1 or args.threads < 1:
        parser.error("width and threads must be positive")
    lib.num_threads(args.threads)
    charges = np.empty((0, 4))
    if args.charges:
        charges = np.loadtxt(args.charges, ndmin=2)
        if charges.shape[1] != 4 or not np.isfinite(charges).all():
            parser.error("expected finite x y z q rows")
    a, b = xyz(args.A), xyz(args.B)
    if args.qm_na and (len(charges) != 1 or charges[0, 3] != 1):
        parser.error("--qm-na needs exactly one +1 site in --charges")
    ma, mb = [run_scf(atoms, charges, args) for atoms in (a, b)]
    if args.qm_na:
        atoms = a + b + [("Na", charges[0, :3])]
        md = run_scf(atoms, np.empty((0, 4)), args, qm_charge=1)
    else:
        md = run_scf(a+b, charges, args)
    extra = md.mol.nao - ma.mol.nao - mb.mol.nao
    report = {"pyscf": __version__, "basis": args.basis, "xc": args.xc,
              "fragment_mm_xyz_angstrom_q_e": charges.tolist(),
              "ab_mm_net_e": 0. if args.qm_na else float(charges[:, 3].sum()),
              "ab_qm_charge_e": md.mol.charge, "explicit_na": args.qm_na,
              "qm_electrons_A_B_complex": [m.mol.nelectron for m in (ma, mb, md)]}
    for name, occ in [("hole", True), ("electron", False)]:
        report[name] = project(ma, mb, md, occ, args.width, extra)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
