"""Regression checks for the site-energy sign, sample identity and device partition."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

from cube.dos.control import normalize
from cube.dos.resources import gpu_tokens

HAS_DOS = all(importlib.util.find_spec(m) for m in ('numpy','scipy','h5py','matplotlib'))


class DeviceLimits(unittest.TestCase):
    def test_visible_devices_are_never_expanded(self):
        self.assertEqual(gpu_tokens(2,'GPU-abc,5,7'), ['GPU-abc','5'])
        self.assertEqual(gpu_tokens(0,None), [])
        for mask in ('', '-1', '2', '2,2'):
            with self.assertRaises(ValueError):
                gpu_tokens(2,mask)

    def test_controls_separate_archive_and_compute(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'geometry.h5').touch()
            src = {'mode':'gdma-thole','input':'geometry.h5','environment-data':'.','gpu-count':0}
            self.assertEqual(normalize(src,root)['environment-data'],str(root))
            for extra in ({'gpu-count':1}, {'frames':'3,3'}, {'inner-radius':60}, {'cpu-cores':0}):
                with self.assertRaises(ValueError):
                    normalize(dict(src,**extra),root)


@unittest.skipUnless(HAS_DOS,'requires DOS extra')
class SiteEnergyTests(unittest.TestCase):
    def test_reused_site_energies_have_volume_and_thermal_normalization(self):
        import h5py
        import numpy as np
        from scipy.constants import elementary_charge, physical_constants
        from scipy.integrate import trapezoid
        from cube.dos.runner import run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with h5py.File(root/'md.h5', 'w') as h:
                h['topology/molecule_id'] = [7]
                h['frames/id'] = [30,90]
                h['frames/time_ps'] = [3.,9.]
                h['frames/cell'] = [np.eye(3)*10, np.eye(3)*20]
            table = root/'site.csv'
            table.write_text('frame,time_ps,mol,EA_site_eV\n90,9,7,3.5\n30,3,7,3.5\n')
            raw = {'mode':'gdma-thole','input':'md.h5','site-energies':'site.csv','output':'results','cpu-cores':1}
            for invalid in (0, -5, float('nan')):
                with self.assertRaises(ValueError):
                    normalize({**raw, 'temperature':invalid},root)
            cfg = normalize(raw, root)
            self.assertEqual(cfg['temperature'], 300)
            result = run(cfg)['electron_filling']
            expected = (1e21+1.25e20)/2
            self.assertAlmostEqual(result['site_density_cm3']/expected, 1.)
            data = np.loadtxt(root/'results/electron-filling.csv',delimiter=',',skiprows=1).T
            grid,dos,n,c = data
            self.assertAlmostEqual(trapezoid(dos,grid)/expected, 1.)
            self.assertAlmostEqual(trapezoid(c,grid)/(elementary_charge*expected), 1.)
            np.testing.assert_allclose(n[[0,-1]]/expected,[0,1],atol=1e-9)
            kt = physical_constants['Boltzmann constant in eV/K'][0]*300
            np.testing.assert_allclose(c.max(),elementary_charge*expected/(4*kt),rtol=2e-4)
            self.assertLess(abs(result['EF_at_peak_eV']+3.5),0.001)
            self.assertTrue(run(cfg,resume=True)['reused'])
            table.write_text(table.read_text().splitlines()[0]+'\n30,3,7,3.5\n')
            with self.assertRaisesRegex(RuntimeError,'incomplete site energies'):
                run(normalize({**raw,'output':'missing'},root))

    def test_environment_exactly_once_and_ionic_signs(self):
        from cube.dos.site_dos import EV,site_rows
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'env.csv'
            header = 'frame,time_ps,mol,neutral_resid,cat_resid,ani_resid,cat_static_eV,cat_induction_eV,ani_static_eV,ani_induction_eV\n'
            row = '20,0.5,17,0,0,0,0.3,-0.5,-0.1,-0.4\n'
            gas = {s:dict(state=s,charge=q,energy_Eh=e,converged=True)
                   for s,q,e in [('neu',0,-4),('cat',1,-3.75),('ani',-1,-4.125)]}
            path.write_text(header+row)
            _,records = site_rows(gas,[path],[(20,0,.5)],[17])
            self.assertAlmostEqual(records[0]['EA_site_eV'], .125*EV+.5)
            self.assertAlmostEqual(records[0]['IE_site_eV'], .25*EV-.2)
            for text in (header,header+row+row,header+row.replace('0.3','nan')):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    site_rows(gas,[path],[(20,0,.5)],[17])

    def test_cpu_multipoles_and_induced_dipoles(self):
        import numpy as np
        from cube.dos import thole,thole_cpu
        x=np.array([[0.,0.,0.],[3.,-1.,2.]])
        s=np.zeros((2,10)); s[:,0]=[1.,-1.]
        groups=np.arange(2)
        calc=thole_cpu.moments(x,s,groups,x,s,groups,True)
        np.testing.assert_allclose(calc[:,3],-1/np.sqrt(14))
        np.testing.assert_allclose(calc[0,:3],x[1]/14**1.5)
        alpha=np.array([1.0,1.2]); field=calc[:,:3]
        energy,mu,_,res=thole_cpu.induction(x,alpha,field,thole_cpu.workspace(2))
        np.testing.assert_allclose(thole.polar_matrix(x,alpha)@mu.ravel(),field.ravel())
        self.assertAlmostEqual(energy,-.5*np.sum(mu*field))
        self.assertLess(res,1e-12)

    @unittest.skipUnless(hasattr(os,'sched_setaffinity'),'Linux resource isolation')
    def test_resource_isolation_and_complete_resume(self):
        import csv
        import h5py
        import json
        from cube.dos.runner import run
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with h5py.File(root/'md.h5','w') as f:
                f['topology/molecule_id']=[7]
                f['frames/id']=[20]
                f['frames/time_ps']=[0.5]
            for s,q,e in [('neu',0,-4),('cat',1,-3.75),('ani',-1,-4.125)]:
                (root/(s+'.json')).write_text(json.dumps(dict(state=s,charge=q,energy_Eh=e,converged=True)))
            source=root/'env-frame20-r30-50.csv'
            source.write_text('frame,time_ps,mol,neutral_resid,cat_resid,ani_resid,cat_static_eV,cat_induction_eV,ani_static_eV,ani_induction_eV\n20,0.5,7,0,0,0,.1,-.3,-.2,-.4\n')
            cfg=normalize({'mode':'gdma-thole','input':'md.h5','environment-data':'.','cpu-cores':1,'gpu-count':0},root)
            before=os.sched_getaffinity(0)
            result=run(cfg)
            self.assertEqual(os.sched_getaffinity(0),before)
            self.assertEqual(len(result['resources']['cpu_affinity']),1)
            self.assertEqual(result['resources']['cuda_visible_devices'],'')
            self.assertEqual(result['sites'],1)
            self.assertAlmostEqual(result['EA']['finite_integral'],1.)
            self.assertTrue(run(cfg,resume=True)['reused'])
            Path(cfg['output'],'site-dos.png').write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError,'changed DOS output'):
                run(cfg,resume=True)

    def test_two_shards_cover_one_frame_and_resume(self):
        import csv
        import h5py
        import numpy as np
        from cube.dos import site_worker
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            params={'elements':np.array(['O','H','H']), 'edges':np.array([[0,1],[0,2]]),
                    'anchors':np.array([[1,2],[0,2],[0,1]])}
            for state,charge in [('neu',0),('cat',1),('ani',-1)]:
                params.update({state+'_q':np.array([float(charge),0.,0.]),state+'_d':np.zeros((3,3)),
                               state+'_Q':np.zeros((3,3,3)),state+'_alpha':np.full(3,.4)})
            np.savez(out/'sites.npz',**params)
            geometry=np.array([[0.,0.,0.],[.96,0.,0.],[-.24,.93,0.]])
            with h5py.File(out/'md.h5','w') as f:
                f['geometry/positions']=np.vstack([geometry+n*4 for n in range(3)])[None,:,:]
                f['frames/cell']=np.eye(3)[None,:,:]*50
                f['frames/pbc']=[[True]*3]
            rows=[]
            for shard in range(2):
                job=dict(settings={'input':str(out/'md.h5'),'inner-radius':9,'outer-radius':12},
                         frames=[(42,0,1.5)],ids=[8,17,22],out=tmp,workers=2,shard=shard,gpu=False)
                site_worker.calculate(job)
                path=out/f'environment-{shard}.csv'
                timestamp=path.stat().st_mtime_ns
                site_worker.calculate(job)
                self.assertEqual(path.stat().st_mtime_ns,timestamp)
                with path.open() as f:
                    rows.extend((int(r['frame']),int(r['mol'])) for r in csv.DictReader(f))
            self.assertEqual(sorted(rows),[(42,8),(42,17),(42,22)])
