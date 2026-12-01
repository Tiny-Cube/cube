"""Compare the determinant matrix element to full CI in a tiny independent test basis."""
import numpy as np
from scipy.linalg import eigh
from pyscf import ao2mo, fci, gto, lib, scf

from capture import coupling

lib.num_threads(1)
m = gto.M(atom=[('H', (0, 0, z)) for z in [0., .9, 1.9, 2.8]],
          charge=1, spin=1, basis='sto-3g', verbose=0)
mf = scf.UHF(m)
orb = eigh(mf.get_hcore(), mf.get_ovlp())[1]
n = orb.shape[1]
ne = m.nelec
h = orb.T @ mf.get_hcore() @ orb
eri = ao2mo.kernel(m, orb)
op = fci.direct_spin1.absorb_h1e(h, eri, n, ne, .5)


def ci_vector(cols):
    weights = []
    for c in cols:
        ids = fci.cistring.gen_occslst(range(n), c.shape[1])
        weights.append(np.linalg.det(c[ids, :]))
    return np.outer(*weights)


gen = np.random.default_rng(20261126)
left = [np.eye(n)[:, :k] for k in ne]
random_right = [np.linalg.qr(gen.normal(size=(n, k)))[0] for k in ne]
swapped = [np.eye(n)[:, [0,3]], left[1]]
for right in [random_right, swapped, left]:
    a, b = ci_vector(left), ci_vector(right)
    ov = np.vdot(a,b)
    hab = np.vdot(a, fci.direct_spin1.contract_2e(op,b,n,ne)) + m.energy_nuc()*ov
    ours = coupling(mf,[orb@c for c in left],[orb@c for c in right],0.,0.)
    np.testing.assert_allclose(ours[:2],[ov,hab],rtol=0,atol=5e-12)
    print(f'S={ov:.9f}, H12={hab:.9f} Ha, error={abs(ours[1]-hab):.2g} Ha')
