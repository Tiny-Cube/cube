"""Side-on spin-density maps by integrating the three block-state spin densities along y."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np
from pyscf import dft, gto, lib
from pyscf.data.nist import BOHR

from capture import LABELS, xyz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    import json
    basis = json.loads((args.run/'results.json').read_text())['basis']
    src = Path(__file__).resolve().parents[1]
    a,b = xyz(src/'A.xyz'), xyz(src/'B.xyz')
    na = np.loadtxt(src/'Na.pc', ndmin=2)[0,:3]
    atoms = a + b + [('Na',na)]
    mol = gto.M(atom=atoms,basis=basis,unit='Angstrom',charge=0,spin=1,verbose=0)
    lib.num_threads(2)
    densities = []
    for key in LABELS:
        with np.load(args.run/f'{key}.npz') as data:
            ca,cb = data['alpha'],data['beta']
        v,c = np.linalg.eigh(ca@ca.T - cb@cb.T)
        keep = np.abs(v)>1.e-9
        densities.append((c[:,keep], v[keep]))
    xs = np.linspace(-7.5,8.5,112)
    zs = np.linspace(-11,10,139)
    ys = np.linspace(-11,11,113)
    xx,zz = np.meshgrid(xs,zs)
    flat = np.column_stack((xx.ravel(),np.zeros(xx.size),zz.ravel()))
    out = np.zeros((3,len(flat)))
    for lo in range(0,len(flat),40):
        coords = np.repeat(flat[lo:lo+40,None,:],len(ys),axis=1)
        coords[:,:,1] = ys
        ao = dft.numint.eval_ao(mol,coords.reshape(-1,3)/BOHR)
        for i,(c,v) in enumerate(densities):
            rho = ((ao @ c)**2) @ v
            out[i,lo:lo+len(coords)] = np.trapezoid(rho.reshape(len(coords),len(ys)),x=ys,axis=1)/BOHR**3
    out = out.reshape(3,len(zs),len(xs))
    peak = float(np.max(np.abs(out)))
    norm = SymLogNorm(linthresh=.002,vmin=-peak,vmax=peak,base=10)
    fig, axes = plt.subplots(1,3,figsize=(8.5,4.75),sharex=True,sharey=True,layout='constrained')
    for ax, name, density in zip(axes,LABELS,out):
        im=ax.pcolormesh(xs,zs,density,cmap='RdBu_r',norm=norm,shading='nearest',rasterized=True)
        for frag,col in [(a,'#283445'),(b,'#283445')]:
            pts=np.array([r for e,r in frag if e=='C'])
            ax.scatter(pts[:,0],pts[:,2],c=col,s=8,linewidths=0)
        ax.scatter(na[0],na[2],marker='+',c='#12151b',linewidths=1.25,s=50)
        ax.set_aspect('equal')
        ax.set_title(f'Electron on {name}')
        ax.set_xlabel('x (Å)')
    axes[0].set_ylabel('z (Å)')
    fig.suptitle(f'Benzene A / benzene B / Na   ·   {basis}\nSpin density integrated along y')
    bar=fig.colorbar(im,ax=axes,shrink=.80)
    bar.set_label('α − β (electrons/Å²)')
    fig.savefig(args.output,dpi=195,bbox_inches='tight')
    print('Spin integrated inside the plotted finite box:',np.trapezoid(np.trapezoid(out,x=xs),x=zs))


if __name__ == '__main__':
    main()
