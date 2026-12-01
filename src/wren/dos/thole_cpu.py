"""CPU reference for the same rank-two multipole interaction and Thole response."""

import numpy as np
from scipy.linalg import solve

arrays = np


def quadrupoles(sites):
    xx, yy, zz, xy, xz, yz = sites[:, 4:].T
    return np.stack([xx, xy, xz, xy, yy, yz, xz, yz, zz], axis=-1).reshape(-1, 3, 3)


def moments(xt, st, mt, xs, ss, ms, energy=False):
    out = np.zeros((len(xt), 4))
    qs = quadrupoles(ss)
    qt = quadrupoles(st) if energy else None
    for i, target in enumerate(xt):
        r = target - xs
        use = ms != mt[i]
        if not use.any():
            continue
        r = r[use]
        inv = 1 / np.linalg.norm(r, axis=1)
        u = r * inv[:, None]
        sites, Q = ss[use], qs[use]
        dip = sites[:, 1:4]
        sn = np.einsum("ij,ij->i", dip, u)
        Qu = np.einsum("ijk,ik->ij", Q, u)
        qn = np.einsum("ij,ij->i", u, Qu)
        field = (sites[:, 0] * inv**2)[:, None] * u + (3 * sn[:, None] * u - dip) * inv[:, None] ** 3
        field += (5 * qn[:, None] * u - 2 * Qu) * inv[:, None] ** 4
        out[i, :3] = field.sum(axis=0)
        if energy:
            tu = u @ qt[i]
            tn = np.einsum("ij,ij->i", u, tu)
            pair = st[i, 0] * (sites[:, 0] * inv + sn * inv**2 + qn * inv**3) - field @ st[i, 1:4]
            pair += (
                sites[:, 0] * tn * inv**3 + (5 * sn * tn - 2 * np.einsum("ij,ij->i", dip, tu)) * inv**4
            )
            pair += (
                (2 * np.einsum("ij,kij->k", qt[i], Q) - 20 * np.einsum("ij,ij->i", tu, Qu) + 35 * tn * qn)
                * inv**5
                / 3
            )
            out[i, 3] = pair.sum()
    return out


def workspace(n):
    return np.empty((3 * n, 3 * n), dtype=float)


def induction(x, alpha, field, mat, start=None):
    if not np.any(field):
        return 0.0, np.zeros_like(field), 0, 0.0
    for i, point in enumerate(x):
        r = point - x
        d = np.linalg.norm(r, axis=1)
        d[i] = 1
        t = 0.39 * d**3 / np.sqrt(alpha[i] * alpha)
        exp = np.exp(-t)
        blocks = ((1 - exp) / d**3)[:, None, None] * np.eye(3)
        blocks -= (3 * (1 - (1 + t) * exp) / d**5)[:, None, None] * r[:, :, None] * r[:, None, :]
        blocks[i] = np.eye(3) / alpha[i]
        mat[3 * i : 3 * i + 3] = blocks.transpose(1, 0, 2).reshape(3, -1)
    b = field.ravel()
    mu = solve(mat, b, assume_a="pos")
    resid = float(np.linalg.norm(mat @ mu - b) / np.linalg.norm(b))
    if not resid < 4e-6:
        raise ValueError(f"polarization residual {resid}")
    return -0.5 * float(mu @ b), mu.reshape(-1, 3), 1, resid
