"""Periodic contacts and MM neighbors for whole molecules and fragments."""
import itertools
import math

import numpy as np


def contact_images(cores, lattice, cutoff, *, include_self=False):
    """All i<j and integer images with min(core_i, core_j+image@cell)<cutoff.

    If contact is possible, |center_j+image@cell-center_i|<Ri+Rj+cutoff.
    Multiplying this bound by each reciprocal-vector norm bounds every image
    integer. Unlike per-atom minimum images, one image moves the WHOLE molecule.
    """
    from scipy.spatial.distance import cdist
    lattice = np.asarray(lattice, dtype=float)
    if lattice.shape != (3, 3) or not np.isfinite(lattice).all() or np.linalg.det(lattice) <= 1e-8:
        raise ValueError('a finite, right-handed nondegenerate 3x3 periodic box is required')
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('cutoff must be positive and finite')
    cores = [np.asarray(c, dtype=float) for c in cores]
    if any(c.ndim != 2 or c.shape[1] != 3 or not len(c) or not np.isfinite(c).all() for c in cores):
        raise ValueError('each core must contain finite 3D coordinates')
    centers = [c.mean(axis=0) for c in cores]
    radii = [np.linalg.norm(c-center, axis=1).max() for c, center in zip(cores, centers)]
    inverse = np.linalg.inv(lattice)
    reciprocal_norm = np.linalg.norm(inverse, axis=0)
    pairs = itertools.combinations_with_replacement if include_self else itertools.combinations
    for i, j in pairs(range(len(cores)), 2):
        fraction = (centers[j]-centers[i])@inverse
        bounds = (radii[i]+radii[j]+cutoff)*reciprocal_norm
        lower = np.ceil(-fraction-bounds-1e-12).astype(int)
        upper = np.floor(-fraction+bounds+1e-12).astype(int)
        counts = upper-lower+1
        if np.any(counts <= 0):
            continue
        if math.prod(map(int, counts)) > 100000:
            raise ValueError('periodic image search exceeds 100000 candidates per pair; inspect box/core/cutoff')
        for shift in itertools.product(*(range(int(lo), int(hi)+1) for lo, hi in zip(lower, upper))):
            if i == j and shift <= (0, 0, 0):
                continue  # Reverse images are supplied by the neighbour list.
            shift = np.asarray(shift, dtype=int)
            distance = float(cdist(cores[i], cores[j]+shift@lattice).min())
            if distance < cutoff:
                yield i, j, shift, distance


def _mm_shells(positions, lattice, cutoff):
    """Both directions of every whole-molecule contact, including self images."""
    shells = [{} for _ in positions]
    for i, j, shift, distance in contact_images(positions, lattice, cutoff, include_self=True):
        if distance < 0.5:
            raise ValueError('QM atom is within 0.5 Angstrom of an MM site; check QM exclusion/coordinates')
        shells[i][j, tuple(map(int, shift))] = distance
        shells[j][i, tuple(map(int, -shift))] = distance
    return shells


def dimer_shell(shells, i, j, shift):
    """Merge MM images in molecule A's cell, keeping the nearest QM atom distance."""
    shell = shells[i].copy()
    for (k, offset), distance in shells[j].items():
        site = (k, tuple(a+b for a, b in zip(offset, shift)))
        shell[site] = min(distance, shell.get(site, distance))
    shell.pop((i, (0, 0, 0)), None)
    shell.pop((j, shift), None)
    return shell
