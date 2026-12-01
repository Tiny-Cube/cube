"""Cross-check finite-MM fields, saved operators, and mixed checkpoint rejection."""
import importlib.util
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec('pyscf'), 'quantum extra required')
class EmbeddedTransferTests(unittest.TestCase):
    def test_common_field_and_rejected_mismatched_inputs(self):
        import numpy as np
        from pyscf import gto, lib, qmmm, scf
        from pyscf.data.nist import HARTREE2EV
        from cube.quantum.checkpoints import save_transfer_checkpoint, calculate_from_checkpoints
        from cube.quantum.control import load_control

        a = [('H', (0, 0, 0)), ('H', (.74, 0, 0))]
        b = [('H', (.3, 0, 3)), ('H', (1.04, 0, 3))]
        sites = np.array([[1., 1., -3.], [2., 1., -2.]])
        charge = np.array([1.1, -.1])

        def solve(points, q, coords=sites):
            mol = gto.M(atom=points, basis='sto-3g', verbose=0, unit='Angstrom')
            bare = scf.RHF(mol)
            if q is None:
                return bare.run()
            embedded = qmmm.mm_charge(bare, coords, q, unit='Angstrom')
            potential = np.zeros_like(bare.get_hcore())
            for pos, value in zip(embedded.mm_mol.atom_coords(), q):
                with mol.with_rinv_origin(pos):
                    potential -= value * mol.intor_symmetric('int1e_rinv')
            np.testing.assert_allclose(embedded.get_hcore()-bare.get_hcore(), potential, atol=1e-12)
            return embedded.run()

        with tempfile.TemporaryDirectory() as directory, lib.with_omp_threads(1):
            root = Path(directory)
            path = root/'transfer.toml'
            path.write_text('schema_version=1\n[input]\nfragment_a="A.chk"\n'
                            'fragment_b="B.chk"\ndimer="AB.chk"\n[output]\nfile="out.json"\n')
            for tag, mf in [('A', solve(a, charge)), ('B', solve(b, charge[::-1], sites[::-1])),
                            ('AB', solve(a+b, charge))]:
                save_transfer_checkpoint(mf, root/f'{tag}.chk')
            job = load_control(path)
            result = calculate_from_checkpoints(job)
            self.assertEqual(result['environment_model'], 'finite_fixed_point_charges')
            self.assertAlmostEqual(result['input']['embedding']['mm_net_charge_e'], 1.)
            for record in result['results'].values():
                method = record['methods']['dipro']
                h = np.array(method['raw_hamiltonian_hartree'])
                s = record['fragment_overlap'][0][1]
                scalar = (h[0, 1] - s * np.trace(h)/2) / (1-s*s)
                self.assertAlmostEqual(scalar*HARTREE2EV, method['coupling_ev'][0][0], places=9)
            # Simulate the converged last-cycle energy lag; the independently
            # saved Fock and the occupied density are unchanged in this case.
            from pyscf.scf import chkfile
            from cube.quantum.checkpoints import _load_checkpoint
            sample = root/'A.chk'
            energies = chkfile.load(str(sample), 'scf/mo_energy')
            for delta, acceptable in ((4e-6, True), (1e-3, False)):
                chkfile.save(str(sample),'scf/mo_energy',energies+delta)
                with self.assertRaisesRegex(ValueError,'Fock and complete MO'):
                    _load_checkpoint(sample,False)
                if acceptable:
                    _,_,_,info = _load_checkpoint(sample,False,canonicalize_embedded=True)
                    self.assertLess(info['saved_fock_residual_hartree'],1e-6)
                    self.assertLess(info['final_density_canonicalization']['occupied_rotation_frobenius'],1e-4)
                else:
                    with self.assertRaisesRegex(ValueError,'orbital energies or occupied'):
                        _load_checkpoint(sample,False,canonicalize_embedded=True)
            chkfile.save(str(sample),'scf/mo_energy',energies)
            for wrong in [solve(b, None), solve(b, charge, sites + [.1, 0., 0.]),
                          solve(b, -charge)]:
                save_transfer_checkpoint(wrong, root/'B.chk')
                with self.assertRaisesRegex(ValueError, 'identical external point charges'):
                    calculate_from_checkpoints(job)


if __name__ == '__main__':
    unittest.main()
