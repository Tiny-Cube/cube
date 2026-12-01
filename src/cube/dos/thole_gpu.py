"""Aperiodic GDMA/Thole droplet in an explicitly image-expanded neutral morphology."""

from pathlib import Path
import cupy as cp
import numpy as np

arrays = cp
source = cp.RawModule(code=Path(__file__).with_name("embedding.cu").read_text())
field_kernel = source.get_function("moments")
matrix_kernel = source.get_function("matrix")


def moments(xt, st, mt, xs, ss, ms, energy=False):
    out = cp.empty((len(xt), 4), dtype=cp.float64)
    field_kernel((len(xt),), (128,), (xt, st, mt, xs, ss, ms, np.int32(len(xs)), np.int32(energy), out))
    return out


def induction(x, alpha, field, mat, start=None):
    n = len(x)
    matrix_kernel(((n + 127) // 128, n), (128,), (x, alpha, np.int32(n), mat))
    root = cp.sqrt(alpha)[:, None]
    b = (root * field).ravel().astype("f")
    z = cp.zeros_like(b) if start is None else (start / root).ravel().astype("f")
    r = b - mat @ z
    p = r.copy()
    rr = cp.dot(r, r)
    normb = float(cp.linalg.norm(b))
    if normb == 0:
        return 0.0, cp.zeros_like(field), 0, 0.0
    for it in range(1, 351):
        if float(rr) ** 0.5 < 4e-7 * normb:
            break
        ap = mat @ p
        pap = cp.dot(p, ap)
        if float(pap) <= 0:
            raise ValueError("unstable Thole matrix")
        step = rr / pap
        z += step * p
        r -= step * ap
        new = cp.dot(r, r)
        p = r + (new / rr) * p
        rr = new
    res = float(cp.linalg.norm(mat @ z - b)) / normb
    if not res < 4e-6:
        raise ValueError(f"polarization residual {res}")
    mu = root * z.reshape(-1, 3)
    return -0.5 * float(cp.sum(mu * field)), mu, it, res


def workspace(n):
    return cp.empty((3 * n, 3 * n), dtype="f")
