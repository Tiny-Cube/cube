"""Field work, signed drift, ionic charge curves and active-site normalization."""
import csv
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DOS = all(find_spec(m) for m in ('numpy', 'scipy', 'h5py', 'matplotlib'))


@unittest.skipUnless(find_spec('scipy'), 'requires transport extra')
class FieldTransport(unittest.TestCase):
    def test_direction_and_derivative_on_periodic_chain(self):
        import numpy as np
        from cube.transport.network import prepare_rates
        from cube.rates import marcus
        data = json.loads((ROOT / 'examples/charge-carrier/chain.json').read_text())
        field = 1e7
        for carrier, sign in [('electron', -1), ('hole', 1)]:
            def response(f):
                return prepare_rates(data, carrier, 300, field_v_m=(f, 0, 0))
            _, _, rows, _, _, mobility, ref = response(field)
            j = data['pairs'][0]['coupling_ev'][carrier]
            lam = data['pairs'][0]['reorganization_ev'][carrier]
            d = 1e-9
            expected = d * (marcus(j, lam, -sign * field*d, 300) - marcus(j, lam, sign * field*d, 300))
            self.assertAlmostEqual(rows[0]['field_work_ev'], sign * field*d)
            self.assertAlmostEqual(rows[1]['delta_g_ev'], sign * field*d)
            self.assertAlmostEqual(expected, mobility['drift_m_s'][0], places=10)
            self.assertAlmostEqual(-expected, response(-field)[5]['drift_m_s'][0], places=10)
            self.assertAlmostEqual(mobility['longitudinal_secant_cm2_Vs'], sign * expected / field * 1e4)
            delta = (response(field + 100)[5]['drift_m_s'][0] - response(field - 100)[5]['drift_m_s'][0])/200
            np.testing.assert_allclose(mobility['tensor_cm2_Vs'][0][0], sign*1e4*delta, rtol=1e-8)
            self.assertNotIn('einstein_mobility_tensor_cm2_Vs', ref)

    def test_bad_field(self):
        from cube.transport.config import normalize
        for field in ('nan,0,0', '1,2', '0,0,1,2'):
            with self.assertRaises(ValueError):
                normalize({'electric-field-v-m': field}, ROOT)


@unittest.skipUnless(DOS, 'requires DOS extra')
class Electrochemistry(unittest.TestCase):
    def test_interval_charge_response_resume_and_sign(self):
        from cube.workflow.control import load_input
        from cube.dos.runner import run
        from scipy.constants import elementary_charge
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / 'input'
            path.write_text((ROOT/'examples/electrochemistry/charging.input').read_text())
            table = folder / 'charging.csv'
            table.write_text('potential_V,channel_charge_e\n0.2,-2\n0.1,-1.5\n0,0\n0.1,-0.5\n')
            cfg = load_input(path).sections['dos']
            result = run(cfg)
            self.assertEqual(result['voltage_count'], 3)
            output = Path(cfg['output'])
            with (output/'differential-capacitance.csv').open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(int(rows[0]['samples_hi']), 2)
            for row in rows:
                self.assertAlmostEqual(float(row['Cdiff_F_cm3']), -10*elementary_charge/1e-20)
            self.assertTrue(run(cfg, resume=True)['reused'])
            table.write_text(table.read_text() + '0.3,-3\n')
            with self.assertRaisesRegex(ValueError, 'changed'):
                run(cfg, resume=True)

    def test_inactive_ions_do_not_supply_electronic_sites(self):
        from cube.dos.filling import read_site_energies
        frames = [(0, 0, 1.0)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'sites.csv'
            p.write_text('frame,time_ps,mol,EA_site_eV\n0,1,1,2\n0,1,2,3\n')
            rows = read_site_energies(p, frames, [1], archive_ids=[1,2])
            self.assertEqual([r['mol'] for r in rows], [1])
            with self.assertRaisesRegex(ValueError,'unknown molecule'):
                read_site_energies(p, frames, [1], archive_ids=[1])

    def test_old_archive_directory_name(self):
        from cube.workflow.hdf_archive import archive_path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            old = path / 'geometry.wren.h5'
            old.touch()
            self.assertEqual(archive_path(path), old)
            new = path / 'geometry.cube.h5'
            new.touch()
            self.assertEqual(archive_path(path), new)
