"""Summarize this frame and write the signed energy differences of its dimer pairs."""
import csv
import json
from pathlib import Path
import h5py
import numpy as np
from cube.dos.filling import read_site_energies
from cube.quantum.cli import _write_result


def summarize(case):
    data, out = case/'data', case/'results'
    out.mkdir(exist_ok=True)
    with h5py.File(data/'geometry.h5') as h:
        frame, = h['frames/id'][:]
        times, = h['frames/time_ps'][:]
        ids = h['topology/molecule_id'][:].tolist()
        pairs = h['neighbors/dimer/qm_mol_id'][:]
        images = h['neighbors/dimer/qm_b_image'][:]
    rows = read_site_energies(data/'site-energies.csv', [(int(frame),0,float(times))], ids)
    g = {row['mol']:-row['EA_site_eV'] for row in rows}
    with (out/'electron-driving-energies.csv').open('w',newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['mol_i','mol_j','image_a','image_b','image_c','G_i_eV','G_j_eV','delta_G_ij_eV','delta_G_ji_eV'])
        for (i,j),image in zip(pairs,images,strict=True):
            w.writerow([i,j,*image,g[i],g[j],g[j]-g[i],g[i]-g[j]])
    report = dict(system='e_006_ether_9-32_0', frame=int(frame), time_ps=float(times),
                  molecules=len(ids), pairs=len(pairs), temperature_K=300)
    for task in ('filling','kmc'):
        path = out/task/'result.json'
        if not path.is_file():
            report[task] = dict(status='awaiting_result')
            continue
        result = json.loads(path.read_text())
        report[task] = dict(status=result['status'])
        if task == 'filling' and result['status']=='completed':
            report[task].update(result['electron_filling'])
        if task == 'kmc' and 'electron' in result.get('carriers',{}):
            carrier = result['carriers']['electron']
            estimate = carrier['estimate']
            report[task].update(reason=estimate['reason'], periodic_rank=carrier['periodic_transport_rank'])
            if 'mobility' in carrier:
                response = carrier['mobility']
                tensor = response['tensor_cm2_Vs']
                report[task].update(mobility_method=response['method'], mobility_tensor_cm2_Vs=tensor,
                                    isotropic_mobility_cm2_Vs=float(np.trace(tensor)/3),
                                    zero_field_drift_m_s=response['zero_field_drift_m_s'])
            elif 'einstein_mobility_tensor_cm2_Vs' in estimate:
                tensor = estimate['einstein_mobility_tensor_cm2_Vs']
                report[task].update(mobility_method='einstein', mobility_tensor_cm2_Vs=tensor,
                                    isotropic_mobility_cm2_Vs=float(np.trace(tensor)/3),
                                    tensor_sem_cm2_Vs=estimate['mobility_tensor_sem_cm2_Vs'])
            if 'relative_95ci_norm' in estimate:
                report[task].update(relative_95ci_norm=estimate['relative_95ci_norm'],
                                    late_window_relative_change=estimate['late_window_relative_change'])
    _write_result(out/'summary.json',report)


if __name__=='__main__':
    summarize(Path(__file__).resolve().parent)
