"""Minimum verification, negative modes and four-point workflow regression tests."""
import csv
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cube.workflow.control import load_input

QC = all(find_spec(name) for name in ('numpy', 'scipy', 'pyscf', 'geometric'))
NH3 = """4
planar ammonia saddle
N 0 0 0
H 1 0 0
H -0.5 0.8660254038 0
H -0.5 -0.8660254038 0
"""


@unittest.skipUnless(QC, 'requires the workflow extra')
class FrequencyTests(unittest.TestCase):
    def test_rigid_subspace_and_hessian_checkpoint(self):
        import numpy as np
        from cube.workflow.minimum_modes import normal_modes, numerical_hessian, WAVENUMBER
        xyz = np.array([[0., 0., -1.], [0., 0., 1.]])
        mass = np.array([1., 2.])
        h = np.zeros((6,6))
        h[2,2] = h[5,5] = 1.
        h[2,5] = h[5,2] = -1.
        np.testing.assert_allclose(normal_modes(h, xyz, mass, False)[0], [WAVENUMBER*1.5**0.5])
        self.assertEqual(len(normal_modes(h, xyz, mass, True)[0]), 6)
        tri = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]])
        self.assertEqual(len(normal_modes(np.eye(9), tri, np.ones(3), False)[0]), 3)
        with TemporaryDirectory() as td:
            cache = Path(td)/'H.npz'
            calls = []
            def grad(q):
                calls.append(1)
                if len(calls) == 3:
                    raise RuntimeError('interrupted')
                return (h@q.ravel()).reshape(q.shape)
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                numerical_hessian(xyz, grad, .002, cache, 'geometry')
            calls.append(1)
            np.testing.assert_allclose(numerical_hessian(xyz, grad, .002, cache, 'geometry'), h)
            self.assertEqual(len(calls), 4+10)

    def test_frozen_negative_translation_and_bounded_repair(self):
        import numpy as np
        from pyscf import gto
        from cube.workflow.minimum_modes import frequency_options, verify_minimum, MinimumNeedsReview
        mol = gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)
        def evaluate(g):
            x,y,z = g.atom_coords()[0]
            return (x*x-1)**2/4+(y*y+z*z)/2, np.array([[x*(x*x-1), y, z]])
        opts = frequency_options({'frequency-mode':'repair', 'imaginary-max-rounds':1})
        with TemporaryDirectory() as td:
            base = Path(td)
            def relax(start, tag, tight):
                self.assertAlmostEqual(abs(start.atom_coords(unit='Angstrom')[0,0]), .05)
                if tag.endswith('plus'):
                    raise RuntimeError('one branch failed')
                return start.set_geom_(np.array([[np.sign(start.atom_coords()[0,0]),0,0]]), unit='Bohr', inplace=False)
            geom, report = verify_minimum(mol,evaluate,relax,base/'ok.json',opts,True,'key')
            self.assertEqual(report['selected'], 'round1-minus')
            self.assertAlmostEqual(abs(geom.atom_coords()[0,0]), 1.)
            self.assertEqual(report['attempts'][0]['negative_modes'], 1)
            with self.assertRaises(MinimumNeedsReview):
                verify_minimum(mol,evaluate,lambda *_: mol,base/'bad.json',opts,True,'key')
            self.assertEqual(json.loads((base/'bad.json').read_text())['status'], 'needs_review')

    def test_imaginary_mode_via_input_and_partial_batch(self):
        from cube.workflow.runner import run_workflow
        with TemporaryDirectory() as td:
            base = Path(td)
            (base/'ammonia.xyz').write_text(NH3)
            (base/'h2.xyz').write_text('2\nH2\nH 0 0 -.38\nH 0 0 .38\n')
            inp = base/'input'
            def control(mode, xyz):
                inp.write_text(f"""$reorganization-energy
do=1
method=hf
basis-set=sto-3g
auxbasis=weigend
threads=1
xyz={xyz}
carriers=hole
frequency-mode={mode}
output={mode}
$end
""")
                return load_input(inp)
            checked = control('check','ammonia.xyz,h2.xyz')
            self.assertEqual(run_workflow(checked), 2)
            with (base/'check/hole.csv').open() as stream:
                self.assertEqual([row['mol'] for row in csv.DictReader(stream)], ['h2'])
            report = json.loads((base/'cube-results/workflow.json').read_text())
            self.assertIn('ammonia', report['tasks']['reorganization-energy']['needs_review'])
            repaired = control('repair','ammonia.xyz')
            self.assertEqual(run_workflow(repaired), 0)
            folder = base/'repair/ammonia'
            state = json.loads((folder/'neutral.frequencies.json').read_text())
            self.assertLess(state['attempts'][0]['frequencies_cm1'][0], -100)
            self.assertEqual(state['status'], 'verified')
            self.assertEqual(state['repair_rounds'], 1)
            self.assertTrue(all(r['negative_modes']==0 for r in state['attempts'][1:]))
            selected, = (r for r in state['attempts'] if r['tag'] == state['selected'])
            result = json.loads((folder/'reorganization.json').read_text())['results']['hole']
            self.assertAlmostEqual(selected['energy_hartree'], result['energies_hartree']['E0_R0'], places=7)
            self.assertEqual(run_workflow(repaired, resume=True), 0)
            (folder/'neutral.frequencies.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'changed/missing'):
                run_workflow(repaired, resume=True)

    def test_soft_mode_with_step_dependent_sign_needs_review(self):
        import numpy as np
        from pyscf import gto
        from cube.workflow.minimum_modes import MinimumNeedsReview, frequency_options, verify_minimum

        mol = gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)
        def evaluate(geom):
            x, y, z = geom.atom_coords()[0]
            energy = (2e-6*x*x + y*y + z*z)/2 - x**4/4
            return energy, np.array([[2e-6*x - x**3, y, z]])

        with TemporaryDirectory() as td:
            report = Path(td)/'weak.json'
            opts = frequency_options({'frequency-mode': 'check'})
            with self.assertRaisesRegex(MinimumNeedsReview, 'sign depends'):
                verify_minimum(mol, evaluate, None, report, opts, True, 'weak')
            attempts = json.loads(report.read_text())['attempts']
            self.assertEqual([row['negative_modes'] for row in attempts], [1, 0])

    def test_conformer_screen(self):
        import numpy as np
        from cube.workflow.minimum_modes import conformer_change

        coords = np.array([[-0.8, 1.3, 0.], [0., 0., 0.], [1.5, 0., 0.], [2.3, -1.3, 0.]])
        charges = [6]*4
        self.assertIsNone(conformer_change(coords, coords+3., charges))
        rotated = coords.copy()
        rotated[-1, 1:] = [0., 1.3]
        self.assertIn('torsion', conformer_change(coords, rotated, charges))
        strained = coords.copy()
        strained[-1, 0] += 3.
        self.assertIn('connectivity', conformer_change(coords, strained, charges))
