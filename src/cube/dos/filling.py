"""Electronic filling of one independent electron-addition site per molecule."""
import csv
from pathlib import Path

import numpy as np


def read_site_energies(path, frames, ids, *, carriers=('electron',), archive_ids=None):
    times = {f: t for f, _, t in frames}
    sites = set(ids)
    known = set(archive_ids) if archive_ids is not None else sites
    values = {}
    with Path(path).open(newline='') as handle:
        reader = csv.DictReader(handle)
        columns = [{'electron':'EA_site_eV', 'hole':'IE_site_eV'}[c] for c in carriers]
        required = ['frame','time_ps','mol',*columns]
        if not set(required) <= set(reader.fieldnames or ()):
            raise ValueError('site-energies requires '+','.join(required))
        for row in reader:
            frame = int(row['frame'])
            if frame not in times:
                continue
            mol = int(row['mol'])
            if mol not in known:
                raise ValueError(f'unknown molecule {mol} in frame {frame}')
            if mol not in sites:
                continue
            energies = {c:float(row[c]) for c in columns}
            if ((frame,mol) in values or not all(np.isfinite(v) for v in energies.values())
                    or not np.isclose(float(row['time_ps']), times[frame], rtol=0, atol=1e-6)):
                raise ValueError(f'invalid or duplicate site energy for frame {frame}, molecule {mol}')
            values[frame,mol] = dict(frame=frame, mol=mol, **energies)
    if len(values) != len(sites)*len(times):
        raise ValueError('incomplete site energies for selected frames and molecule IDs')
    return list(values.values())


def write_filling(out, archive, frames, rows, temperature):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from scipy.constants import elementary_charge, physical_constants
    from scipy.special import expit

    if 'frames/cell' not in archive:
        raise ValueError('volume DOS requires frames/cell in the MD archive')
    volumes = {}
    for frame, index, _ in frames:
        cell = np.asarray(archive['frames/cell'][index], dtype=float)
        if cell.shape != (3,3) or not np.all(np.isfinite(cell)):
            raise ValueError(f'invalid cell in frame {frame}')
        volume = abs(np.linalg.det(cell))*1e-24
        if not np.isfinite(volume) or volume <= 0:
            raise ValueError(f'invalid volume in frame {frame}')
        volumes[frame] = volume
    energy = -np.array([r['EA_site_eV'] for r in rows])
    weight = np.array([1/(len(frames)*volumes[r['frame']]) for r in rows])
    kt = physical_constants['Boltzmann constant in eV/K'][0]*temperature
    sigma = 0.05
    margin = max(8*sigma, 25*kt)
    low, high = energy.min()-margin, energy.max()+margin
    # Resolve sharp thermal peaks; include site energies explicitly even at very low T.
    regular = np.linspace(low, high, min(20001, max(801, int((high-low)/min(0.001, kt/10))+1)))
    axis = np.unique(np.concatenate((regular, energy))) if kt/10 < regular[1]-regular[0] else regular
    # Evaluate exact kernels in bounded blocks, independent of the number of MD frames.
    dos = np.zeros_like(axis)
    density = np.zeros_like(axis)
    capacitance = np.zeros_like(axis)
    for start in range(0,len(axis),256):
        region = slice(start,start+256)
        for j in range(0,len(energy),512):
            subset = slice(j,j+512)
            de = axis[region,None]-energy[subset]
            weights = weight[subset]
            dos[region] += np.exp(-0.5*(de/sigma)**2) @ weights / (sigma*np.sqrt(2*np.pi))
            f = expit(de/kt)
            density[region] += f @ weights
            capacitance[region] += (f*expit(-de/kt)) @ weights * (elementary_charge/kt)
    with (out/'electron-filling.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['energy_eV','volume_DOS_cm-3_eV-1','electron_density_cm-3','Cfill_F_cm-3'])
        writer.writerows(zip(axis,dos,density,capacitance,strict=True))
    fig = Figure(figsize=(9,4), layout='constrained')
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1,2)
    left.plot(axis,dos)
    left.set(xlabel='Electron addition energy (eV)', ylabel='Volume DOS (cm⁻³ eV⁻¹)')
    right.plot(axis,capacitance)
    right.set(xlabel='Fermi energy (eV)', ylabel='Filling capacitance (F cm⁻³)', title=f'{temperature:g} K')
    fig.savefig(out/'electron-filling.png', dpi=170)
    peak = int(np.argmax(capacitance))
    return dict(temperature_K=temperature, gaussian_sigma_eV=sigma, frame_volumes_cm3=volumes,
                site_density_cm3=float(weight.sum()), EF_at_peak_eV=float(axis[peak]),
                peak_Cfill_F_cm3=float(capacitance[peak]))
