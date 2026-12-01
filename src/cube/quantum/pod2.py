"""POD2 with pairwise Löwdin correction (Ghan et al., DOI 10.1021/acs.jctc.0c00887)."""
import numpy as np

from .coupling import host


def project(mol, atom_groups, fock, overlap, carriers, config, orbital_indices, xp, ao_order=None):
    """Use atom groups in the original molecule; matrices may have permuted AO rows."""
    from pyscf.data.nist import HARTREE2EV

    if len(atom_groups) != 2 or any(not len(group) for group in atom_groups):
        raise ValueError('POD2 needs two nonempty atom selections')
    atoms = [i for group in atom_groups for i in group]
    if any(type(i) is not int or not 0 <= i < mol.natm for i in atoms) or len(set(atoms)) != len(atoms):
        raise ValueError('POD2 atom selections must be distinct, disjoint and in range')
    slices = mol.aoslice_by_atom()
    inverse = np.argsort(ao_order) if ao_order is not None else np.arange(mol.nao_nr())
    spaces = []
    for group in atom_groups:
        indices = np.concatenate([inverse[slices[i, 2]:slices[i, 3]] for i in group])
        ao = xp.asarray(indices)
        metric = overlap[xp.ix_(ao, ao)]
        values, vectors = xp.linalg.eigh(metric)
        if float(values[0]) <= 1e-8 * float(values[-1]):
            raise ValueError('POD2 fragment AO overlap is singular or ill-conditioned')
        # Orthogonalize inside this fragment only, to solve F C = S C eps.
        transform = vectors / xp.sqrt(values)
        block = fock[xp.ix_(ao, ao)]
        energies, rotation = xp.linalg.eigh(transform.T @ block @ transform)
        coeff = transform @ rotation
        columns = xp.arange(len(energies))
        coeff *= xp.where(coeff[xp.argmax(xp.abs(coeff), axis=0), columns] < 0, -1., 1.)
        nuclear_charge = sum(int(mol.atom_charge(i)) for i in group)
        nocc = (nuclear_charge + 1) // 2  # VOTCA neutral-reference convention
        spaces.append((ao, host(energies), coeff, nocc))

    (ao_a, ea, ca, occ_a), (ao_b, eb, cb, occ_b) = spaces
    cross = xp.ix_(ao_a, ao_b)
    out = {}
    for carrier in carriers:
        explicit = (orbital_indices or {}).get(carrier)
        selected = []
        for side, (_, levels, _, occupied) in enumerate(spaces):
            sector = np.arange(occupied) if carrier == 'hole' else np.arange(occupied, len(levels))
            if not len(sector) or occupied > len(levels):
                raise ValueError(f'no POD2 {carrier} reference orbitals on fragment {side+1}')
            frontier = sector[-1] if carrier == 'hole' else sector[0]
            if explicit is None:
                chosen = sector[np.abs(levels[sector]-levels[frontier])*HARTREE2EV <= config.degeneracy_tolerance_ev].tolist()
            else:
                chosen = list(explicit[side])
                if not chosen or len(set(chosen)) != len(chosen) or any(type(i) is not int or i not in sector for i in chosen):
                    raise ValueError('POD2 orbital index outside selected carrier sector or duplicated')
            selected.append(chosen)
        ia, ib = selected
        left, right = ca[:, ia], cb[:, ib]
        s = host(left.T @ overlap[cross] @ right)
        raw = host(left.T @ fock[cross] @ right)
        denominator = 1 - s*s
        if np.any(denominator <= 1e-8):
            raise ValueError('POD2 fragment orbital pair overlap is singular or ill-conditioned')
        j = (raw - .5*(ea[ia, None]+eb[None, ib])*s) / denominator * HARTREE2EV
        if not np.all(np.isfinite(j)):
            raise ValueError('nonfinite POD2 coupling')
        out[carrier] = dict(status='ok', coupling_ev=j.tolist(), coupling_mev=(1000*j).tolist(),
                            scalar_magnitude_ev=float(abs(j[0, 0])) if j.shape == (1, 1) else None,
                            orbital_indices_a=ia, orbital_indices_b=ib, neutral_reference_occupied=[occ_a, occ_b],
                            orbital_energies_a_ev=(ea[ia]*HARTREE2EV).tolist(),
                            orbital_energies_b_ev=(eb[ib]*HARTREE2EV).tolist(),
                            pair_overlap=s.tolist(), raw_hamiltonian_hartree=raw.tolist(),
                            orthogonalization='pairwise_lowdin', density='converged_dimer')
    return out
