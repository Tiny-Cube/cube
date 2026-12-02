"""Write two synthetic frames with two conjugated butadienes across a cell boundary."""

from pathlib import Path
import sys

import MDAnalysis as mda
import numpy as np
from cube.workflow.hdf_archive import write_archive


def make_archive(output):
    xyz = np.array(
        [
            [-1.92, 0.86, 0],
            [-0.72, 0.22, 0],
            [0.72, -0.22, 0],
            [1.92, -0.86, 0],
            [-2.8, 0.26, 0],
            [-2, 1.93, 0],
            [-0.55, 1.28, 0],
            [0.55, -1.28, 0],
            [2, -1.93, 0],
            [2.8, -0.26, 0],
        ]
    )
    bonds = [(0, 1), (1, 2), (2, 3), (0, 4), (0, 5), (1, 6), (2, 7), (3, 8), (3, 9)]
    universe = mda.Universe.empty(20, trajectory=True)
    elements = (['C'] * 4 + ['H'] * 6) * 2
    for name, values in [
        ('names', elements),
        ('elements', elements),
        ('ids', list(range(1, 21))),
        ('masses', ([12.0] * 4 + [1.0] * 6) * 2),
        ('charges', np.zeros(20)),
    ]:
        universe.add_TopologyAttr(name, values)
    universe.add_bonds(bonds + [(a + 10, b + 10) for a, b in bonds])

    def read(frame):
        a = xyz + [4, 4, 1.0]
        b = xyz + [4.2, 4, 17.0 + 0.2 * frame]
        universe.atoms.positions = np.vstack((a, b))
        return universe.atoms.fragments, np.diag([20.0, 20.0, 20.0]), float(frame), {}

    options = {
        'frame': 0,
        'fragments_cutoff': 5.0,
        'dimers_cutoff': 5.0,
        'fragment-file': str(Path(__file__).with_name('core.txt')),
        'output': str(output),
    }
    return write_archive(
        options,
        {'model': 'synthetic butadiene pair'},
        (2, read, None, None, lambda: universe.bonds.indices),
        False,
    )


if __name__ == '__main__':
    print(make_archive(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name('geometry.h5')))
