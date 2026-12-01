"""Compare the implemented POD2 against independent generalized eigenproblems."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec('pyscf') and find_spec('scipy'), 'quantum extra required')
class Pod2Tests(unittest.TestCase):
    def test_dimer_checkpoint_with_interleaved_fragments_and_linker(self):
        import numpy as np
        from scipy.linalg import eigh
        from pyscf import gto, lib, scf
        from pyscf.data.nist import HARTREE2EV
        from cube.quantum.checkpoints import calculate_from_checkpoints, save_transfer_checkpoint
        from cube.quantum.control import load_control

        # Two H2 groups and an unassigned He atom included in the SCF.
        with TemporaryDirectory() as directory, lib.with_omp_threads(1):
            root = Path(directory)
            mol = gto.M(atom='H 0 0 0; H 3 0 0; He 1.4 2.2 0; H 0 0 .74; H 3.1 0 .74', basis='sto-3g', verbose=0)
            mf = scf.RHF(mol).run(conv_tol=1e-12)
            save_transfer_checkpoint(mf, root/'ab.chk')
            inp = root/'input.toml'
            inp.write_text('schema_version=1\n[input]\ndimer="ab.chk"\n[calculation]\nmethods=["pod2"]\n'
                           '[fragments]\na_atoms=[1,4]\nb_atoms=[2,5]\n[output]\nfile="out.json"\n')
            result = calculate_from_checkpoints(load_control(inp))
            self.assertFalse(result['scf_executed'])
            self.assertEqual(set(result['scf']), {'dimer'})
            a, b = [0,3], [1,4]
            s, f = mf.get_ovlp(), mf.get_fock(dm=mf.make_rdm1())
            ea,ca = eigh(f[np.ix_(a,a)],s[np.ix_(a,a)])
            eb,cb = eigh(f[np.ix_(b,b)],s[np.ix_(b,b)])
            for k,carrier in enumerate(('hole','electron')):
                ov = ca[:,k] @ s[np.ix_(a,b)] @ cb[:,k]
                raw = ca[:,k] @ f[np.ix_(a,b)] @ cb[:,k]
                expected = (raw-.5*(ea[k]+eb[k])*ov)/(1-ov**2)*HARTREE2EV
                self.assertAlmostEqual(abs(expected), result['results'][carrier]['methods']['pod2']['scalar_magnitude_ev'], places=10)
            inp.write_text(inp.read_text().replace('b_atoms=[2,5]', 'b_atoms=[1,5]'))
            with self.assertRaisesRegex(ValueError,'overlap'):
                load_control(inp)
