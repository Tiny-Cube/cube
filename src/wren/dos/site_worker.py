"""Evaluate a disjoint shard of frame/site pairs on one visible device."""

import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np

from wren.quantum.cli import _write_result
from wren.workflow.dimers import file_hash
from . import thole


def calculate(job):
    if job["gpu"]:
        from . import thole_gpu as backend
    else:
        from . import thole_cpu as backend

    settings, ids, out = job["settings"], job["ids"], Path(job["out"])
    with np.load(out / "sites.npz") as f:
        params = dict(f)
    edges = params.pop("edges")
    masses = np.array([thole.MASS[z] for z in params["elements"]])
    target = out / f"environment-{job['shard']}.csv"
    marker = target.with_suffix(".json")
    if marker.is_file():
        if not target.is_file() or json.loads(marker.read_text())["sha256"] != file_hash(target):
            raise ValueError(f"changed completed site-energy shard: {target}")
        return
    tmp = target.with_suffix(".partial")
    with h5py.File(settings["input"]) as h5, tmp.open("w", newline="") as dest:
        writer = None
        for seq, (frame, index, t) in enumerate(job["frames"]):
            first = (job["shard"] - seq * len(ids)) % job["workers"]
            if first >= len(ids):
                continue
            cell = np.asarray(h5["frames/cell"][index], dtype=float)
            if (
                not np.all(h5["frames/pbc"][index])
                or not np.isfinite(cell).all()
                or abs(np.linalg.det(cell)) < 1e-8
            ):
                raise ValueError(f"frame {frame} requires a finite 3D periodic cell")
            x = np.asarray(h5["geometry/positions"][index], dtype=float).reshape(len(ids), len(masses), 3)
            lens = np.linalg.norm(x[:, edges[:, 0]] - x[:, edges[:, 1]], axis=-1)
            if not np.isfinite(x).all() or lens.min() < 0.65 or lens.max() > 2.4:
                raise ValueError(f"frame {frame} needs whole molecules in angstrom")
            axes = thole.axes(x, params["anchors"])
            stamps = {s: thole.multipoles(params, s, axes) for s in ("neu", "cat", "ani")}
            for center in range(first, len(ids), job["workers"]):
                row = dict(frame=frame, time_ps=t, mol=ids[center])
                row.update(
                    thole.one(
                        x,
                        cell,
                        center,
                        masses,
                        params,
                        stamps,
                        settings["inner-radius"],
                        settings["outer-radius"],
                        backend,
                    )
                )
                if writer is None:
                    writer = csv.DictWriter(dest, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                dest.flush()
                if job["gpu"]:
                    backend.cp.get_default_memory_pool().free_all_blocks()
    tmp.replace(target)
    _write_result(marker, {"sha256": file_hash(target)})


if __name__ == "__main__":
    calculate(json.load(sys.stdin))
