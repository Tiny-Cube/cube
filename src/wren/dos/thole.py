"""Prepare rank-two GDMA sites and fit Thole atomic response to each state's FCHK tensor."""

import itertools

import numpy as np
from scipy.optimize import brentq

BOHR = 0.529177210903
BASE = {"C": 1.334, "H": 0.496, "N": 1.073, "O": 0.837, "S": 2.926}
K = 14.3996454784255  # eV Angstrom per e^2
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "S": 32.06}


def read_mps(path):
    lines = iter(path.read_text().splitlines())
    entries = []
    for line in lines:
        if " Rank " not in line:
            continue
        fields = line.split()
        if fields[-1] != "2":
            raise ValueError(line)
        q = float(next(lines))
        z, x, y = map(float, next(lines).split())
        a, b, c, d, e = np.asarray(next(lines).split(), float) * BOHR**2
        s = np.sqrt(3) / 2
        Q = [[-a / 2 + s * d, s * e, s * b], [s * e, -a / 2 - s * d, s * c], [s * b, s * c, a]]
        entries.append(
            (fields[0], np.array(fields[1:4], float), q, np.array([x, y, z]) * BOHR, np.array(Q))
        )
    return [np.asarray(v) for v in zip(*entries)]


def polar_matrix(x, al):
    n = len(x)
    r = x[:, None, :] - x[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", r, r)
    np.fill_diagonal(r2, 1)
    ir = 1 / np.sqrt(r2)
    t = 0.39 * r2**1.5 / np.sqrt(al[:, None] * al[None, :])
    exp = np.exp(-t)
    a = (1 - exp) * ir**3
    b = 3 * (1 - (1 + t) * exp) * ir**5
    m = a[:, :, None, None] * np.eye(3) - b[:, :, None, None] * r[:, :, :, None] * r[:, :, None, :]
    m[np.arange(n), np.arange(n)] = np.eye(3) / al[:, None, None]
    return m.transpose(0, 2, 1, 3).reshape(n * 3, n * 3)


def fit(x, al0, target):
    field = np.tile(np.eye(3), (len(x), 1))

    def response(s):
        m = polar_matrix(x, al0 * s)
        np.linalg.cholesky(m)
        return field.T @ np.linalg.solve(m, field)

    def volume(t):
        return np.linalg.det(t) ** (1 / 3)

    f = lambda s: volume(response(s)) - volume(target)
    scale = brentq(f, 0.45, 2.1, xtol=1e-10)
    return scale, response(scale)


def choose_anchors(x, edges):
    # Prefer heavy neighbors, then the sine of the angle in the reference geometry.
    elements = x[0]
    pos = x[1]
    n = len(pos)
    adj = [set() for _ in range(n)]
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    anchors = []
    for i in range(n):
        near = sorted(adj[i])
        if not near:
            raise ValueError(f"no bonds for atom {i + 1}")
        candidates = near if len(near) >= 2 else sorted(adj[near[0]] - {i})
        options = []
        for j in near:
            for k in candidates:
                if j == k:
                    continue
                a = pos[j] - pos[i]
                b = pos[k] - pos[i]
                angle = np.linalg.norm(np.cross(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
                if angle > 0.2:
                    options.append(
                        (
                            (int(elements[j] != "H") + int(elements[k] != "H"), round(angle, 4), -j, -k),
                            (j, k),
                        )
                    )
        if not options:
            raise ValueError(f"no non-collinear local axes for atom {i + 1}")
        anchors.append(max(options)[1])
    return np.array(anchors)


def axes(x, anchors):
    u = x[..., anchors[:, 0], :] - x
    v = x[..., anchors[:, 1], :] - x
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    z = np.cross(u, v)
    zn = np.linalg.norm(z, axis=-1, keepdims=True)
    if not np.isfinite(zn).all() or np.min(zn) < 0.05:
        raise ValueError("Ill-defined local axes")
    z /= zn
    return np.stack((u, np.cross(z, u), z), axis=-1)


def multipoles(params, name, r):
    Q = r @ params[name + "_Q"] @ r.swapaxes(-2, -1)
    dip = (r @ params[name + "_d"][..., None])[..., 0]
    charges = np.broadcast_to(params[name + "_q"], dip.shape[:-1])
    return np.concatenate(
        (charges[..., None], dip, Q[..., [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]), axis=-1
    )


def cluster(x, cell, center, masses, outer):
    com = np.average(x, weights=masses, axis=1)
    # Recenter each complete molecule near the target, retaining every distinct image inside the sphere.
    inv = np.linalg.inv(cell)
    frac = (com - com[center]) @ inv
    offsets = -np.rint(frac).astype(int)
    extent = np.ceil(outer * np.linalg.norm(inv, axis=0) + 0.5).astype(int)
    ids = []
    shifts = []
    distances = []
    for delta in itertools.product(*(range(-int(i), int(i) + 1) for i in extent)):
        image = offsets + delta
        dist = np.linalg.norm(com - com[center] + image @ cell, axis=1)
        select = dist <= outer
        ids.extend(np.flatnonzero(select))
        shifts.extend(image[select])
        distances.extend(dist[select])
    order = np.argsort(distances)
    ids = np.asarray(ids)[order]
    if ids[0] != center or np.any(np.asarray(shifts)[order][0] != 0):
        raise ValueError("ambiguous central molecule in periodic cluster")
    return ids, np.asarray(shifts)[order] @ cell, np.asarray(distances)[order]


def one(x, cell, center, masses, params, state, inner, outer, backend):
    arrays = backend.arrays

    def xp(a):
        return arrays.ascontiguousarray(arrays.asarray(a))

    ids, tr, distance = cluster(x, cell, center, masses, outer)
    nm = x.shape[1]
    npol = int(np.sum(distance <= inner))
    n = npol * nm
    pos = xp((x[ids] + tr[:, None, :]).reshape(-1, 3))
    neutral = xp(state["neu"][ids].reshape(-1, 10))
    group = xp(np.repeat(np.arange(len(ids), dtype="i"), nm))
    al = xp(np.tile(params["neu_alpha"], npol))
    base = backend.moments(pos[:n], neutral[:n], group[:n], pos, neutral, group)[:, :3].copy()
    mat = backend.workspace(n)
    e0, mu, it, res = backend.induction(pos[:n], al, base, mat)
    row = {
        "polarizable_molecules": npol,
        "total_molecules": len(ids),
        "neutral_iter": it,
        "neutral_resid": res,
    }
    for label in ["cat", "ani"]:
        delta = xp(state[label][center] - state["neu"][center])
        change = backend.moments(pos[:n], neutral[:n], group[:n], pos[:nm], delta, group[:nm])[:, :3]
        de = K * float(
            arrays.sum(backend.moments(pos[:nm], delta, group[:nm], pos, neutral, group, True)[:, 3])
        )
        al[:nm] = xp(params[label + "_alpha"])
        e, _, it, res = backend.induction(pos[:n], al, base + change, mat, start=mu)
        row.update(
            {
                label + "_static_eV": de,
                label + "_induction_eV": K * (e - e0),
                label + "_iter": it,
                label + "_resid": res,
            }
        )
    return row
