"""Combine two independently relaxed valence configurations per benzene with one Na state."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, block_diag
from pyscf import df, gto, lib
from pyscf.data.nist import HARTREE2EV
from capture import xyz


def element(mol, fitter, a, b, s, h):
    """Cofactor contraction directly with the fitted two-electron integrals."""
    phase = 1.
    cols = []
    for ca, cb in zip(a,b):
        u, w, vt = np.linalg.svd(ca.T @ s @ cb)
        phase *= np.linalg.slogdet(u)[0] * np.linalg.slogdet(vt)[0]
        cols.append((ca@u, cb@vt.T, w))
    spin = int(np.argmin([w[-1] for _,_,w in cols]))
    bra,ket,w = cols[spin]
    u,v,small = bra[:,-1],ket[:,-1],w[-1]
    cols[spin] = (bra[:,:-1],ket[:,:-1],w[:-1])
    pairs = []
    for bra,ket,w in cols:
        if w.min()<1e-8:
            raise ValueError('Two or more singular occupied-overlap directions')
        phase *= np.prod(w)
        pairs.append((bra,ket/w))
    e = mol.energy_nuc() + sum(np.sum(left*(h@right)) for left,right in pairs)
    mixed = u @ h @ v
    for packed in fitter.loop(48):
        ints = lib.unpack_tril(packed)
        total = np.zeros(len(ints))
        ex = 0.
        for i,(left,right) in enumerate(pairs):
            ir = ints @ right
            t = left.T @ ir
            total += np.trace(t,axis1=1,axis2=2)
            ex += np.einsum('kij,kji->',t,t)
            if i==spin:
                mixed -= np.sum((u@ir)*((ints@v)@left))
        e += .5*(total@total-ex)
        mixed += total @ ((ints@v)@u)
    return phase*small,phase*(small*e+mixed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('first',type=Path)
    p.add_argument('second',type=Path)
    p.add_argument('--basis',default='6-31+g(d)')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    lib.num_threads(1)
    src=Path(__file__).resolve().parents[1]
    atoms=xyz(src/'A.xyz')+xyz(src/'B.xyz')+[('Na',np.loadtxt(src/'Na.pc')[:3])]
    mol=gto.M(atom=atoms,basis=args.basis,unit='Angstrom',charge=0,spin=1,verbose=0)
    fitter=df.DF(mol,auxbasis='def2-universal-jkfit')
    s=mol.intor_symmetric('int1e_ovlp')
    h=mol.intor_symmetric('int1e_kin')+mol.intor_symmetric('int1e_nuc')
    for run in (args.first, args.second):
        record=json.loads((run/'results.json').read_text())
        if record['model']!='DF block-localized UHF' or record['basis'].lower()!=args.basis.lower():
            p.error(f'Expected block-UHF orbitals in the same basis: {run}')
    result={'basis':args.basis,'method':'DF-UHF nonorthogonal CI; separate three-state models for A and B'}
    for site in ['A','B']:
        states=[]
        for folder, label in [(args.first,site),(args.second,site),(args.first,'Na')]:
            with np.load(folder/(label+'.npz')) as f:
                occ=[f['alpha'],f['beta']]
                for c,n in zip(occ,mol.nelec):
                    if c.shape!=(mol.nao,n) or not np.allclose(c.T@s@c,np.eye(n),atol=1e-8,rtol=0):
                        raise ValueError(f'Orbital dimensions or AO metric mismatch in {folder}')
                states.append(occ)
        metric=np.eye(3)
        H=np.empty((3,3))
        for i in range(3):
            for j in range(i+1):
                ov,hab=element(mol,fitter,states[i],states[j],s,h)
                metric[i,j]=metric[j,i]=ov
                H[i,j]=H[j,i]=hab
        if np.min(np.linalg.eigvalsh(metric))<1e-5:
            raise ValueError('Valence configurations are linearly dependent')
        S2=metric[:2,:2]
        shift=H[2,2]
        Hshift=H-shift*metric
        _,c=eigh(Hshift[:2,:2],S2)
        t=block_diag(c,1.)
        H0=t.T @ Hshift @ t
        S0=t.T @ metric @ t
        l,z=eigh(S0)
        x=(z/np.sqrt(l))@z.T
        horth=x @ H0 @ x
        # Name the two coupled channels by increasing energy within the ring block.
        levels,rot=eigh(horth[:2,:2])
        result[site]={'determinant_overlap':metric.tolist(),'determinant_H_Ha':H.tolist(),
                      'NOCI_ring_above_Na_eV':((levels-horth[2,2])*HARTREE2EV).tolist(),
                      'NOCI_abs_J_meV':np.abs(rot.T@horth[:2,2]*HARTREE2EV*1000).tolist(),
                      'pairwise_original_abs_J_meV':[
                            float(abs((H[i,2]-.5*metric[i,2]*(H[i,i]+shift))/(1.-metric[i,2]**2))*HARTREE2EV*1000)
                            for i in [0,1]]}
        print(site,result[site],flush=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
