"""Volumetric differential capacitance of an equilibrated charge–potential series."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from scipy.constants import elementary_charge

from cube.quantum.cli import _write_result
from cube.workflow.dimers import file_hash
from .checkpoint_pool import output_lock


def interval_capacitances(source, volume):
    """Average replicate signed channel charges and take adjacent secant slopes."""
    charges = defaultdict(list)
    with source.open(newline='', encoding='utf-8-sig') as stream:
        rows = csv.DictReader(stream)
        if not {'potential_V', 'channel_charge_e'} <= set(rows.fieldnames or ()):
            raise ValueError('expected columns potential_V,channel_charge_e')
        for line, row in enumerate(rows, 2):
            try:
                potential, charge = float(row['potential_V']), float(row['channel_charge_e'])
                if not math.isfinite(potential) or not math.isfinite(charge):
                    raise ValueError
            except (ValueError, TypeError) as exc:
                raise ValueError(f'invalid charge or potential at line {line}') from exc
            charges[potential].append(charge)
    potentials = sorted(charges)
    if len(potentials) < 2:
        raise ValueError('at least two distinct equilibrium potentials are required')
    mean = {v: math.fsum(charges[v]) / len(charges[v]) for v in potentials}
    intervals = []
    for lo, hi in zip(potentials, potentials[1:]):
        slope = (mean[hi] - mean[lo]) / (hi - lo)
        intervals.append(dict(potential_lo_V=lo, potential_hi_V=hi, potential_mid_V=(lo + hi) / 2,
                              charge_lo_e=mean[lo], charge_hi_e=mean[hi], samples_lo=len(charges[lo]),
                              samples_hi=len(charges[hi]), Cdiff_F_cm3=slope * elementary_charge / (volume * 1e-24)))
    return intervals


def run_capacitance(settings, *, resume):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    source, out = Path(settings['input']), Path(settings['output'])
    names = ('differential-capacitance.csv', 'differential-capacitance.png')
    result = out / 'result.json'
    if source.resolve() in {(out / name).resolve() for name in (*names, result.name)}:
        raise ValueError('capacitance output overlaps the input')
    volume = settings['reference-volume-angstrom3']
    request = {'settings': settings, 'table_sha256': file_hash(source), 'implementation_sha256': file_hash(__file__)}
    with output_lock(out):
        if result.exists() and resume:
            old = json.loads(result.read_text())
            if (old.get('request') != request or old.get('status') != 'completed'
                    or any(not (out / n).is_file() or file_hash(out / n) != old['output_sha256'].get(n) for n in names)):
                raise ValueError('capacitance input or output changed since the completed calculation')
            return dict(old, reused=True, output=str(result))
        if any((out / n).exists() for n in (*names, result.name)):
            raise ValueError('capacitance output exists; use --resume or choose another directory')
        intervals = interval_capacitances(source, volume)
        if file_hash(source) != request['table_sha256']:
            raise ValueError('charge–potential table changed during reading')
        with TemporaryDirectory(dir=out) as staging:
            stage = Path(staging)
            with (stage / names[0]).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=intervals[0])
                writer.writeheader()
                writer.writerows(intervals)
            fig = Figure(figsize=(6, 4), layout='constrained')
            FigureCanvasAgg(fig)
            ax = fig.subplots()
            ax.stairs([r['Cdiff_F_cm3'] for r in intervals],
                      [intervals[0]['potential_lo_V'], *[r['potential_hi_V'] for r in intervals]], baseline=None)
            ax.set(xlabel='Channel potential vs reference (V)', ylabel='Differential capacitance (F cm⁻³)')
            fig.savefig(stage / names[1], dpi=160)
            for name in names:
                (stage / name).replace(out / name)
        record = dict(status='completed', mode=settings['mode'], scope='equilibrated_channel_charge_response',
                      voltage_count=len(intervals) + 1, reference_volume_angstrom3=volume, request=request,
                      output_sha256={n: file_hash(out / n) for n in names})
        _write_result(result, record)
    return dict(record, output=str(result), reused=False)
