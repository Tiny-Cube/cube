"""Index all 100 matching, completed electron calculations for Cube KMC."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from cube.quantum.cli import _write_result


def index(case, monomers):
    system = json.loads((monomers/'system.json').read_text())
    with h5py.File(case/'data/geometry.h5') as h:
        frame, = h['frames/id'][:]
        hashes = json.loads(h.attrs['provenance'])['sha256']
        if (system['system'] != 'e_006_ether_9-32_0' or system['frame'] != frame or
                any(hashes[k] != system['source_sha256'][k] for k in ('tpr','gro','xtc'))):
            raise ValueError('different morphology or MD frame in the reorganization run')
        ids = h['topology/molecule_id'][:]
        off = h['topology/molecule_offset'][:]
        xyz = h['geometry/positions'][0].astype(float)
        elements = h['topology/element'].asstr()[:]
    if len(ids) != 100:
        raise ValueError('expected 100 sites')
    inventory = {int(m['mol']):m for m in system['molecules']}
    checked = {}
    pending = []
    for identity, begin, end in zip(ids,off[:-1],off[1:],strict=True):
        label = str(identity)
        folder = monomers/'inputs'/label
        path = folder/'result'/label/'reorganization.json'
        if not path.is_file():
            pending.append(label)
            continue
        doc = json.loads(path.read_text())
        if doc.get('status') != 'completed':
            pending.append(label)
            continue
        if not (doc['schema']=='cube-reorganization-1' and doc['environment']=='qmmm'
                and doc['embedding']['mm_frozen'] and doc['embedding']['qm_mm_vdw_included']):
            raise ValueError(f'{label}: unexpected reorganization model')
        atoms = doc['input']['atoms']
        coords = np.array([r for _,r in atoms])
        ref = xyz[begin:end]
        if ([s for s,_ in atoms] != list(elements[begin:end]) or
                not np.allclose(coords-coords.mean(axis=0), ref-ref.mean(axis=0), atol=1e-6, rtol=0)):
            raise ValueError(f'{label}: mismatched molecule or geometry')
        for name in ('coordinates.extxyz','topology.json','forcefield.json'):
            if hashlib.sha256((folder/name).read_bytes()).hexdigest() != inventory[int(identity)]['sha256'][name]:
                raise ValueError(f'{label}: changed {name}')
        points = doc['results']['electron']['single_points']
        if len(points) != 4 or not all(r['converged'] for r in points.values()):
            raise ValueError(f'{label}: incomplete electron four-point calculation')
        checked[label] = doc
    if pending:
        raise RuntimeError(f'{len(checked)}/100 completed; missing or unfinished sites: {", ".join(pending)}')
    result = {}
    for label, doc in checked.items():
        name = f'reorganization/{label}.json'
        _write_result(case/'data'/name,doc)
        result[label] = name
    _write_result(case/'data/reorganization-index.json',result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('monomers',type=Path,help='directory containing system.json and inputs/<mol>')
    args = parser.parse_args()
    index(Path(__file__).resolve().parent, args.monomers.resolve())
