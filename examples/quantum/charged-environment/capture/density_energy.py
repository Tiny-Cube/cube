"""B3LYP single-point energy on each saved UHF density in the same diffuse basis."""
import argparse
import json
from pathlib import Path
from pyscf import gto,lib
from pyscf.data.nist import HARTREE2EV
import numpy as np
from capture import local_potential,xyz


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--basis',default='6-31+g(d)')
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    lib.num_threads(1)
    base=Path(__file__).resolve().parents[1]
    atoms=xyz(base/'A.xyz')+xyz(base/'B.xyz')+[('Na',np.loadtxt(base/'Na.pc')[:3])]
    m=gto.M(atom=atoms,unit='Angstrom',basis=args.basis,spin=1,charge=0,verbose=0)
    mf=m.UKS(xc='b3lyp').density_fit(auxbasis='def2-universal-jkfit')
    mf.grids.level=3
    mf.grids.build()
    s=mf.get_ovlp()
    e={}
    for key in ['A','B','Na']:
        with np.load(args.run/(key+'.npz')) as data:
            occ=[data[k] for k in ['alpha','beta']]
        for c,n in zip(occ,m.nelec):
            if c.shape!=(m.nao,n) or not np.allclose(c.T@s@c,np.eye(n),atol=1e-8,rtol=0):
                raise ValueError('Mismatch between saved orbitals and requested AO geometry/basis')
        dm=np.array([c@c.T for c in occ])
        v=local_potential(mf,occ,dm)
        e[key]=float(mf.energy_tot(dm,vhf=v))
        print(key,e[key],flush=True)
    result={'method':'B3LYP single-point on block-localized UHF density (no orbital reoptimization)',
            'basis':args.basis,'energy_Ha':e,'capture_delta_E_eV':
                {k:(e['Na']-e[k])*HARTREE2EV for k in ['A','B']}}
    args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
