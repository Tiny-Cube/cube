"""Mixed topology, periodic fragment identities and independent distance criteria."""
import importlib.util
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wren.workflow.control import load_input
from wren.workflow.calculations import FRAGMENT_EXTRACTION

EXAMPLE = Path(__file__).resolve().parents[1]/'examples/fragments'


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('h5py','MDAnalysis')), 'workflow extra required')
class TypedFragmentTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.control = load_input(EXAMPLE/'input')
        self.settings = dict(self.control.sections[FRAGMENT_EXTRACTION],output=str(self.root/'test.h5'))

    def extract(self):
        from wren.workflow.dimers import extract_dimers_monomers_fragments
        return extract_dimers_monomers_fragments(self.settings)

    def test_two_frames_and_independent_mm_cutoffs(self):
        import h5py
        from wren.workflow.hdf_archive import frame_summary, read_frame, read_fragment_frame
        path = self.extract()
        self.assertEqual(self.control.execution_plan(only=[FRAGMENT_EXTRACTION])['tasks'],[FRAGMENT_EXTRACTION])
        frame = read_frame(path,0)
        self.assertEqual(frame['schema'],'wren-geometry/2')
        fragments = read_fragment_frame(path,1)
        self.assertEqual([r['number'] for r in fragments['one_fragment']],[1,2,1,1])
        self.assertEqual([r['mol_id'] for r in fragments['two_fragment']],[[7,7],[7,31],[7,19]])
        self.assertEqual(frame['core_atom_numbers_by_type'],{'MOL_A':[1,3],'MOL_B':[1],'ION':[]})
        self.assertEqual([r['two_fragment_count'] for r in frame_summary(path)],[2,3])
        with h5py.File(path) as h:
            g = h['neighbors']
            self.assertEqual(g['cluster'].id,g['monomer'].id)
            self.assertEqual(h['topology/molecule_type'].asstr()[:].tolist(),['MOL_A','MOL_B','MOL_B','ION'])
            self.assertEqual(g['one_fragment/local_atom_numbers_one_based'][:].tolist(),[3,1,1,1])
            self.assertEqual(g['one_fragment/mol_id'][:].tolist(),[7,7,19,31])
            self.assertEqual(g['one_fragment/number'][:].tolist(),[1,2,1,1])
            self.assertEqual(g['one_fragment/frame_ptr'][:].tolist(),[0,4,8])
            self.assertEqual(g['one_fragment/fragment_id'][:].tolist(),[1,2,3,4]*2)
            self.assertEqual(g['dimer/frame_ptr'][:].tolist(),[0,1,3])
            self.assertEqual(g['cluster/mm_ptr'][:].tolist(),[0]*9)
            self.assertEqual(g['dimer/qm_mol_id'][0].tolist(),[7,19])
            self.assertEqual(g['dimer/qm_b_image'][0].tolist(),[-1,0,0])
            self.assertEqual(g['dimer/mm_mol_id'][:2].tolist(),[31,44])
            self.assertEqual(g['dimer/mm_min_angstrom'][:2].tolist(),[2,2])
        self.settings.update(output=str(self.root/'reverse.h5'), **{'dimers-qmmm-cutoff':0.95,'monomers-qmmm-cutoff':2.4})
        with h5py.File(self.extract()) as h:
            self.assertEqual(len(h['neighbors/dimer/mm_mol_id']),0)
            self.assertGreater(len(h['neighbors/cluster/mm_mol_id']),0)

    def test_entry_and_dependency_routing(self):
        import shutil
        for file in EXAMPLE.iterdir():
            shutil.copyfile(file,self.root/file.name)
        path = self.root/'input'
        extraction = path.read_text().replace('do = 1','')
        main = '$charge-carrier\ndo = 1\nget_dimers_monomers_fragments = 1\n$end\n'
        path.write_text(main+extraction)
        plan = load_input(path).execution_plan()
        self.assertEqual(plan['tasks'],[FRAGMENT_EXTRACTION])
        self.assertEqual(plan['module_owners'][FRAGMENT_EXTRACTION],['charge-carrier'])
        path.write_text(main+extraction.replace('format = hdf5','format = xyz'))
        with self.assertRaisesRegex(ValueError,'format = hdf5'):
            load_input(path)
        path.write_text(main+extraction.replace('frame = 0','do = 0\nframe = 0'))
        with self.assertRaisesRegex(ValueError,'conflicting switches'):
            load_input(path).execution_plan()

    def test_images_distinct_and_strict_boundaries(self):
        import h5py
        import numpy as np
        self.settings.update(fragments_cutoff=10.1,dimers_cutoff=1.5)
        with h5py.File(self.extract()) as h:
            self.assertEqual(len(h['neighbors/dimer/qm_mol_id']),0)
            two = h['neighbors/two_fragment']
            one = h['neighbors/one_fragment']
            mols = h['topology/molecule_id'][:].tolist()
            off = h['topology/molecule_offset'][:]
            for k in (0,1):
                positions = h['geometry/positions'][k]
                cell = h['frames/cell'][k]
                coords = []
                for row,owner in enumerate(one['mol_id'][:]):
                    a,b = one['atom_ptr'][row:row+2]
                    local = one['local_atom_numbers_one_based'][a:b] - 1
                    coords.append(positions[off[mols.index(owner)]+local])
                expected = {}
                for i,j in itertools.combinations_with_replacement(range(len(coords)),2):
                    for img in itertools.product(range(-2,3),repeat=3):
                        if i==j and img <= (0,0,0):
                            continue
                        diff = coords[i][:,None,:] - (coords[j] + np.array(img)@cell)
                        d = np.linalg.norm(diff,axis=2).min()
                        if d < 10.1:
                            expected[i+1,j+1,img] = d
                a,b = two['frame_ptr'][k:k+2]
                actual = {(i,j,tuple(s)):d for (i,j),s,d in zip(two['fragment_id'][a:b],two['b_image'][a:b],
                                                               two['min_angstrom'][a:b],strict=True)}
                self.assertEqual(len(expected),b-a)
                self.assertEqual(actual,expected)
                same = np.equal(*two['mol_id'][a:b].T)
                np.testing.assert_array_equal(two['same_molecule'][a:b],same)
                intra = same & ~np.any(two['b_image'][a:b],axis=1)
                np.testing.assert_array_equal(two['intramolecular'][a:b],intra)
                self.assertTrue(np.any(same & ~intra))
        self.settings.update(output=str(self.root/'strict.h5'),fragments_cutoff=1.5)
        with h5py.File(self.extract()) as h:
            self.assertEqual(h['neighbors/two_fragment/frame_ptr'][:].tolist(),[0,0,0])

    def test_topology_name_matching_and_selectors(self):
        import numpy as np
        from types import SimpleNamespace
        from wren.workflow.fragments import read_types, bind_types
        class Molecule(SimpleNamespace):
            def __len__(self):
                return len(self.names)
        mol = Molecule(names=['C','N'],elements=['C','N'],moltypes=np.array(['native','native']))
        p = self.root/'core.txt'
        p.write_text('$MOL_A# label\ntopology-type = native\nfragment_1 = " 1 2 "\nfragment_2 = "2"\n$end\n'
                     '$MOL_B\nmolecule-ids = 8-9\nfragment_1 = ""\n$end\n')
        layout = bind_types(read_types(p),[mol]*3,[7,8,9])
        self.assertEqual(layout.molecule_types,['MOL_A','MOL_B','MOL_B'])
        self.assertEqual(layout.cores,[[0,1],[],[]])
        self.assertEqual(len(layout.fragments),2)
        with self.assertRaisesRegex(ValueError,'unknown'):
            bind_types(read_types(p),[mol,mol],[7,8])
        for bad in ('fragment_1 = "0"','fragment_1 = "2 2"','fragment_1 = "3"','fragment_1 = "3'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                p.write_text('$native\n'+bad+'\n$end\n')
                bind_types(read_types(p),[mol],[7])
