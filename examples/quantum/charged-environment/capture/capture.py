"""Vertical electron transfer in A/B/Na using block-localized UHF and determinant coupling."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh, solve_triangular
from scipy.optimize import minimize, root
from pyscf import __version__, dft, gto, lib, scf
from pyscf.data.nist import HARTREE2EV

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from charged_dipro import xyz

LABELS = ('A', 'B', 'Na')


def orth(c, s):
    """Return occupied orbitals orthonormal in the AO metric. Preserve determinant phase."""
    l = np.linalg.cholesky(c.T @ s @ c)
    return solve_triangular(l, c.T, lower=True).T


def trace(a, b):
    return np.sum(a * np.swapaxes(b, -2, -1))


def populations(mol, densities, fragments, level=4):
    """Real-space Becke populations from individual atomic quadrature grids."""
    grid = dft.gen_grid.Grids(mol)
    grid.level = level
    coords, weights = grid.get_partition(mol, grid.gen_atomic_grids(mol),
                    grid.radii_adjust, grid.atomic_radii, grid.becke_scheme, concat=False)
    atom_values = []
    for pts, w in zip(coords, weights):
        value = np.zeros(len(densities))
        for k in range(0, len(w), 384):
            a = dft.numint.eval_ao(mol, pts[k:k+384])
            block = a.T @ (a * w[k:k+384, None])
            value += np.einsum('ij,kji->k', block, densities)
        atom_values.append(value)
    atom_values = np.array(atom_values)
    return np.array([atom_values[fr].sum(axis=0) for fr in fragments])


def pi_subspace(mol, ring):
    """Two benzene pi* angular combinations from the six carbon 2pz functions."""
    sym = mol.ao_labels(fmt=False)
    ao = [i for i, (at, _, shell, axis) in enumerate(sym)
          if ring.start <= at < ring.stop and shell == '2p' and axis == 'z']
    if len(ao) != 6:
        raise ValueError('Expected six reference carbon 2pz functions')
    trial = np.zeros((mol.nao, 2))
    theta = np.arange(6) * np.pi/3
    trial[ao] = np.column_stack((np.cos(2*theta), np.sin(2*theta)))
    return orth(trial, mol.intor_symmetric('int1e_ovlp'))


def spin_orbital(occ, s):
    # In an M_S=1/2 determinant this alpha orbital has no occupied beta partner.
    u, _, _ = np.linalg.svd(occ[0].T @ s @ occ[1], full_matrices=True)
    return occ[0] @ u[:,-1]


def occupied_jk(mf, occ, dm):
    """Contract PySCF's fitted three-center integrals with occupied spin orbitals."""
    nao = mf.mol.nao
    densities = np.asarray(dm).reshape(2, -1)
    j = np.zeros_like(np.asarray(dm))
    k = np.zeros_like(np.asarray(dm))
    for packed in mf.with_df.loop(48):
        b = lib.unpack_tril(packed)
        flat = b.reshape(len(b), -1)
        j += ((densities @ flat.T) @ flat).reshape(2,nao,nao)
        for spin, c in enumerate(occ):
            y = (b.reshape(-1, nao) @ c).reshape(len(b), nao, c.shape[1])
            y = y.transpose(1, 0, 2).reshape(nao, -1)
            k[spin] += y @ y.T
    return j,k


def local_potential(mf, occ, dm):
    j,k = occupied_jk(mf, occ, dm)
    if not hasattr(mf, "xc"):
        return j.sum(axis=0)-k
    # PySCF supplies the hybrid functional, xc quadrature, and KS energy tags.
    def fitted_jk(mol, density, hermi=1):
        if density is not dm or hermi!=1:
            raise ValueError('Unexpected density in hybrid exchange')
        return j,k
    with lib.temporary_env(mf, get_jk=fitted_jk):
        return mf.get_veff(dm=dm)


def choose_pi(vec, ao_map, n, s, trial, previous, branch):
    """Fill the closed core and follow a valence pi* SOMO by maximum overlap."""
    candidates = ao_map @ vec[:,n-1:]
    weight = np.sum((trial.T @ s @ candidates)**2, axis=0)
    best = np.sort(np.argsort(weight)[-2:])
    if previous is None:
        chosen = best[branch]
    else:
        chosen = best[np.argmax(np.abs(previous @ s @ candidates[:,best]))]
    if weight[chosen] < .10:
        raise ValueError(f'Lost pi* orbital: trial projection {weight[chosen]:.3g}')
    selected = np.r_[np.arange(n-1), n-1+chosen]
    return vec[:,selected], candidates[:,chosen]


def refine_blocks(mf, blocks, sidx, fock, s, h, excited):
    """Optimize local occupied/virtual rotations in a nonsingular local orbital chart."""
    charts = []
    direction = []
    for spin, bl in enumerate(blocks):
        for b, c in zip(sidx, bl):
            n = c.shape[1]
            q = orth(b, s)
            z = np.linalg.qr(q.T @ s @ c, mode="complete")[0]
            o, v = q @ z[:,:n], q @ z[:,n:]
            eo, uo = eigh(o.T @ fock[spin] @ o)
            ev, uv = eigh(v.T @ fock[spin] @ v)
            gap = ev[:,None] - eo
            scale = (2*np.maximum(np.abs(gap),0.01))**-.5
            charts.append((o@uo, v@uv, scale))
            direction.extend(np.where(gap<0,-1.,1.).ravel())
    nelem = [scale.size for _,_,scale in charts]
    cuts = np.cumsum(nelem)[:-1]

    def unpack(x):
        cols = [o + v @ (d.reshape(scale.shape)*scale)
                for d,(o,v,scale) in zip(np.split(x,cuts),charts)]
        return [cols[:len(sidx)],cols[len(sidx):]]

    def value_gradient(x):
        raw = [np.column_stack(c) for c in unpack(x)]
        occ = [orth(c,s) for c in raw]
        dm = np.array([c@c.T for c in occ])
        veff = local_potential(mf,occ,dm)
        e = float(mf.energy_tot(dm,h,veff))
        grad = []
        for spin,c in enumerate(raw):
            inv = np.linalg.solve(c.T@s@c,c.T).T
            f = (h+veff[spin]) @ inv
            derivative = 2*(f - s @ dm[spin] @ f)
            n0 = 0
            for o,v,scale in charts[spin*len(sidx):(spin+1)*len(sidx)]:
                n = o.shape[1]
                grad.extend(((v.T @ derivative[:,n0:n0+n])*scale).ravel())
                n0 += n
        return e,np.asarray(grad)

    zero = np.zeros(sum(nelem))
    if excited:
        # A valence anion can be an excited stationary point above diffuse orbitals.
        # Solve the stationarity equations without minimizing toward the diffuse state.
        def residual(x):
            return value_gradient(x)[1]*direction
        fit = root(residual,zero,method='krylov',options={'fatol':1e-7,'maxiter':12,
                   'jac_options':{'rdiff':2e-5,'inner_maxiter':15}})
    else:
        fit = minimize(value_gradient,zero,jac=True,method='L-BFGS-B',
                       options={'ftol':1.e-15,'gtol':1.e-7,'maxiter':100,'maxcor':15})
    print('orbital refinement:',fit.message, 'evaluations:',fit.nfev, file=sys.stderr,flush=True)
    return unpack(fit.x)


def localized(mf, frag_slices, electrons, slabel, init, seed=None, pi_trial=None, branch=0, refine_after=180):
    """Optimize each occupied spin block in its own AO span, with inter-block Pauli projection."""
    s, h = mf.get_ovlp(), mf.get_hcore()
    sidx = [np.eye(len(s))[:, f] for f in frag_slices]
    tracked = None
    blocks = []
    for spin in range(2):
        if seed is None:
            bl = []
            for i,(b,count) in enumerate(zip(sidx,electrons[spin])):
                vec = eigh(b.T @ init[spin] @ b, b.T @ s @ b)[1]
                if pi_trial is not None and spin==0 and LABELS[i]==slabel:
                    coeff, tracked = choose_pi(vec, b, count, s, pi_trial, None, branch)
                else:
                    coeff = vec[:,:count]
                bl.append(b @ coeff)
            blocks.append(bl)
        else:
            bl = []
            for i, b in enumerate(sidx):
                # Each original occupied block is the column span of these AO rows.
                u, w, _ = np.linalg.svd(b.T @ seed[spin], full_matrices=False)
                n = electrons[spin][i]
                if w[n-1] < 1e-6 or (len(w)>n and w[n]>1.e-8):
                    raise ValueError('Starting orbitals are not compatible with fragment populations')
                bl.append(b @ u[:,:n])
            blocks.append(bl)
    if seed is not None and pi_trial is not None:
        tracked = spin_orbital(seed, s)
    mix = lib.diis.DIIS()
    mix.space = 8
    last_e = None
    for cycle in range(max(224,refine_after+48)):
        occ = [orth(np.column_stack(bl), s) for bl in blocks]
        dm = np.array([c @ c.T for c in occ])
        # Tag occupied factors so PySCF can build exchange in occupied space.
        coeff = np.array([occ[0], np.pad(occ[1], ((0,0),(0,1)))])
        occno = np.ones((2, coeff.shape[2]))
        occno[1,-1] = 0
        dm = lib.tag_array(dm, mo_coeff=coeff, mo_occ=occno)
        v = local_potential(mf, occ, dm)
        fock = np.array(h + v)
        e = float(mf.energy_tot(dm, h, v))
        projected, errs = [], []
        for spin, bl in enumerate(blocks):
            proj_spin = []
            for i, b in enumerate(sidx):
                other = orth(np.column_stack([c for j, c in enumerate(bl) if j != i]), s)
                pb = b - other @ (other.T @ s @ b)
                q = orth(pb, s)
                # q spans B projected away from *all other occupied orbitals*.
                fp = q.T @ fock[spin] @ q
                cproj = orth(q.T @ s @ bl[i], np.eye(q.shape[1]))
                p = cproj @ cproj.T
                errs.append((fp @ p - p @ fp).ravel())
                proj_spin.append((q, pb.T @ s @ q))
            projected.append(proj_spin)
        err = np.concatenate(errs)
        residual = float(np.max(np.abs(err)))
        if cycle % 8 == 0:
            print(slabel, cycle, f'{e:.10f}', f'{residual:.2g}', file=sys.stderr, flush=True)
        if last_e is not None and abs(e-last_e) < 2e-9 and residual < 8e-7:
            if np.max(np.abs(v-mf.get_veff(dm=dm))) > 1e-8:
                raise RuntimeError('Fitted occupied-space Fock disagrees with PySCF')
            return occ, dm, {'energy_Ha':e, 'cycles':cycle+1, 'orbital_residual_Ha':residual}
        last_e = e
        if cycle == refine_after and residual > 8e-7:
            blocks = refine_blocks(mf, blocks, sidx, fock, s, h, pi_trial is not None)
            mix = lib.diis.DIIS()
            mix.space = 10
            continue
        if cycle >= 1:
            fock = mix.update(fock, xerr=err)
        for spin, bl in enumerate(blocks):
            for i, (q, transform) in enumerate(projected[spin]):
                # q.T S pb maps AO-block coefficients into the projected orthonormal basis.
                vec = eigh(q.T @ fock[spin] @ q)[1]
                count = electrons[spin][i]
                if pi_trial is not None and spin==0 and LABELS[i]==slabel:
                    coeff, tracked = choose_pi(vec, q, count, s, pi_trial, tracked, branch)
                else:
                    coeff = vec[:, :count]
                bl[i] = sidx[i] @ np.linalg.solve(transform.T, coeff)
    raise RuntimeError(f'{slabel}: block SCF failed, residual={residual:g}')


def coupling(mf, left, right, eleft, eright):
    """Corresponding-orbital Slater–Condon matrix element, stable also at one zero overlap."""
    s, h = mf.get_ovlp(), mf.get_hcore()
    phase = 1.
    parts = []
    for a, b in zip(left, right):
        u, w, vt = np.linalg.svd(a.T @ s @ b)
        phase *= np.linalg.slogdet(u)[0] * np.linalg.slogdet(vt)[0]
        parts.append((a @ u, b @ vt.T, w))
    weakest = int(np.argmin([p[2][-1] for p in parts]))
    rest = []
    product = phase
    for spin, (bra, ket, w) in enumerate(parts):
        if spin == weakest:
            t = np.outer(ket[:, -1], bra[:, -1])
            smallest = w[-1]
            bra, ket, w = bra[:, :-1], ket[:, :-1], w[:-1]
        if w.min() < 1e-8:
            raise ValueError('Multiple near-zero occupied-overlap singular values')
        product *= np.prod(w)
        rest.append((ket / w) @ bra.T)
    rest = np.array(rest)
    j, k = mf.get_jk(dm=rest, hermi=0)
    v = j.sum(axis=0) - k
    e_rest = mf.energy_nuc() + trace(h, rest.sum(axis=0)) + 0.5 * trace(v, rest)
    ov = product * smallest
    hab = product * (smallest * e_rest + trace(h + v[weakest], t))
    if abs(1-ov**2) < 1e-8:
        return ov, hab, None
    effective = (hab - 0.5*ov*(eleft+eright)) / (1-ov**2)
    return ov, hab, effective


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--basis', default='6-31+g(d)')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--refine-sites', nargs='+', choices=LABELS, default=list(LABELS),
                   help='allow orbital refinement for these fragments after the specified iterations')
    p.add_argument('--refine-after', type=int, default=180, help='SCF iteration at which to refine a stalled orbital solution')
    p.add_argument('--pi-branch', type=int, choices=[0,1], help='follow one of two donor valence π* initial roots')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--start', type=Path, help='use previously optimized same-basis block orbitals as seeds')
    p.add_argument('--b3lyp', action='store_true', help='independent block-UKS energies and spin densities')
    args = p.parse_args()
    if args.threads < 1 or args.refine_after < 1:
        p.error('threads and refine-after must be positive')
    lib.num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parents[1]
    a, b = xyz(src/'A.xyz'), xyz(src/'B.xyz')
    site = np.loadtxt(src/'Na.pc', ndmin=2)
    if site.shape != (1, 4) or site[0, 3] != 1:
        raise ValueError('Expected one +1 Na site')
    atoms = a + b + [('Na', site[0, :3])]
    mol = gto.M(atom=atoms, basis=args.basis, unit='Angstrom', spin=1, charge=0, verbose=0)
    mf = (mol.UKS(xc='b3lyp') if args.b3lyp else scf.UHF(mol)).density_fit(auxbasis='def2-universal-jkfit')
    if args.b3lyp:
        mf.grids.level = 3
    mf.conv_tol = 1e-10
    bounds = [0, len(a), len(a+b), len(atoms)]
    fr = [slice(i,j) for i,j in zip(bounds,bounds[1:])]
    ao = mol.aoslice_by_atom()
    frag_slices = [slice(ao[x.start,2], ao[x.stop-1,3]) for x in fr]
    # A failed rerun cannot leave an old success report beside new orbitals.
    (args.out/'results.json').unlink(missing_ok=True)
    states, densities, records = {}, {}, {}
    init = None
    for active, name in enumerate(LABELS):
        beta = np.array([21,21,5])
        alpha = beta.copy()
        alpha[active] += 1
        seed = None
        if args.start and (args.start/f'{name}.npz').is_file():
            with np.load(args.start/f'{name}.npz') as data:
                seed = [data[k] for k in ['alpha','beta']]
        if init is None and seed is None:
            init = mf.get_fock(dm=mf.get_init_guess(key="minao"))
        trial = pi_subspace(mol, fr[active]) if active<2 and args.pi_branch is not None else None
        refine = args.refine_after if name in args.refine_sites else 180
        occ, dm, records[name] = localized(mf, frag_slices, (alpha,beta), name, init, seed, trial, args.pi_branch, refine)
        states[name], densities[name] = occ, dm
        records[name]['S2'] = float(scf.uhf.spin_square(occ, mf.get_ovlp())[0])
        np.savez_compressed(args.out/f'{name}.npz', alpha=occ[0], beta=occ[1])
    cation = gto.M(atom=atoms, basis=args.basis, unit='Angstrom', spin=0, charge=1, verbose=0)
    ref = (cation.RKS(xc='b3lyp') if args.b3lyp else scf.RHF(cation)).density_fit(auxbasis='def2-universal-jkfit')
    if args.b3lyp:
        ref.grids.level = 3
    ref.conv_tol = 1e-10
    ref.kernel()
    if not ref.converged:
        raise RuntimeError('94-electron reference failed')
    mf.kernel(dm0=densities['Na'])
    if not mf.converged:
        raise RuntimeError('Unconstrained 95-electron SCF failed')
    densities['free'] = mf.make_rdm1()
    states['free'] = [c[:,o>0] for c,o in zip(mf.mo_coeff,mf.mo_occ)]
    records['free'] = {'energy_Ha': float(mf.e_tot), 'S2':float(mf.spin_square()[0])}
    names = [*LABELS, 'free']
    density = np.array([mat for key in names for mat in
                  (densities[key][0]-densities[key][1], densities[key].sum(axis=0)-ref.make_rdm1())])
    pop = populations(mol, density, fr)
    if np.max(np.abs(pop.sum(axis=0)-1.)) > .002:
        raise ValueError('Real-space spin or added electron density failed integration')
    for i,key in enumerate(names):
        unpaired = spin_orbital(states[key], mf.get_ovlp())
        records[key]['pi_star_trial_weight_A_B'] = [
            float(np.sum((pi_subspace(mol, ring).T @ mf.get_ovlp() @ unpaired)**2)) for ring in fr[:2]]
        records[key]['Becke_spin_A_B_Na'] = pop[:,2*i].tolist()
        records[key]['Becke_added_electrons_A_B_Na'] = pop[:,2*i+1].tolist()
        records[key]['energy_above_Na_eV'] = float((records[key]['energy_Ha']-records['Na']['energy_Ha'])*HARTREE2EV)
    transfer = {}
    for name in ([] if args.b3lyp else LABELS):
        l, r = states[name], states['Na']
        el, er = records[name]['energy_Ha'], records['Na']['energy_Ha']
        ov, h12, j = coupling(mf, l, r, el, er)
        if name == 'Na':
            if abs(h12/ov-er) > 1e-7:
                raise ValueError('Diagonal determinant matrix element disagrees with SCF energy')
            continue
        ov2, _, j2 = coupling(mf, r, l, er, el)
        if abs(ov-ov2)>1e-9 or abs(j-j2)>1e-8:
            raise ValueError('Off-diagonal Hamiltonian failed Hermiticity')
        transfer[name+'-Na'] = {'overlap':float(ov),'H12_Ha':float(h12),
                        'abs_J_meV':float(abs(j)*HARTREE2EV*1000)}
    report={'pyscf':__version__,'model':('DF block-localized UKS B3LYP' if args.b3lyp else 'DF block-localized UHF'),
            'pi_branch':args.pi_branch,'basis':args.basis,'auxbasis':'def2-universal-jkfit','electrons':mol.nelectron,
            'cation_reference_Ha':float(ref.e_tot),'states':records,'couplings':transfer}
    (args.out/'results.json').write_text(json.dumps(report, indent=2,allow_nan=False)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
