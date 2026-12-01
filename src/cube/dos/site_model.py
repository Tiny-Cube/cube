"""Reference-state preparation and GPU evaluation for polarizable site DOS."""

from concurrent.futures import ThreadPoolExecutor
import os
import sys
import json
from pathlib import Path
import subprocess

import numpy as np

from cube.quantum.cli import _write_result
from cube.workflow.dimers import file_hash
from .checkpoint_pool import CheckpointPool
from . import thole

STATES = {"neu": ("neutral-fchk", 0), "cat": ("cation-fchk", 1), "ani": ("anion-fchk", -1)}
RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05}


def reference(path, charge):
    from pyscf.data.elements import ELEMENTS

    fields = {}
    wanted = {
        "Charge",
        "Multiplicity",
        "Atomic numbers",
        "Current cartesian coordinates",
        "Dipole Moment",
        "Polarizability",
    }
    with Path(path).open() as stream:
        for line in stream:
            name = line[:40].strip()
            if name not in wanted:
                continue
            n = int(line.split()[-1])
            if "N=" in line[40:]:
                values = []
                while len(values) < n:
                    row = stream.readline()
                    if not row:
                        raise ValueError(f"truncated {name} in {path}")
                    values.extend(row.replace("D", "E").split())
                fields[name] = np.asarray(values, dtype=float)
            else:
                fields[name] = n
            if wanted == fields.keys():
                break
    if wanted - fields.keys():
        raise ValueError(f"{path} lacks {sorted(wanted - fields.keys())}")
    if fields["Charge"] != charge or fields["Multiplicity"] != 1 + abs(charge):
        raise ValueError(f"wrong charge or spin multiplicity in {path}")
    sym = np.array([ELEMENTS[int(i)] for i in fields["Atomic numbers"]])
    xyz = fields["Current cartesian coordinates"].reshape(len(sym), 3) * thole.BOHR
    a, b, c, d, e, f = fields["Polarizability"]
    tensor = np.array([[a, b, d], [b, c, e], [d, e, f]]) * thole.BOHR**3
    if not np.all(np.isfinite(tensor)) or np.linalg.eigvalsh(tensor).min() <= 0:
        raise ValueError(f"invalid polarizability in {path}")
    return sym, xyz, fields["Dipole Moment"], tensor


def multipole_state(state, path, ref, exe, root):
    sym, xyz, dipole, _ = ref
    charge = STATES[state][1]
    for radial, angular in [(80, 590), (100, 1202), (140, 2030)]:
        work = root / f"{state}-{radial}-{angular}"
        work.mkdir(exist_ok=True)
        source = work / "input.fchk"
        if not source.exists():
            source.symlink_to(path)
        if source.resolve() != Path(path).resolve():
            raise ValueError(f"wrong FCHK in {work}")
        deck = (
            f"File input.fchk\nAngstrom\nMultipoles\n Switch 4\n Grid radial {radial} Lebedev {angular}\n"
            " Limit 2\n Punch result.mps\nStart\nFinish\n"
        )
        result = work / "result.mps"
        marker = work / "quadrature.json"
        if marker.is_file():
            saved = json.loads(marker.read_text())
            if not result.is_file() or file_hash(result) != saved["mps_sha256"]:
                raise ValueError(f"changed GDMA result in {work}")
        else:
            (work / "input.gdma").write_text(deck)
            result.unlink(missing_ok=True)  # Discard incomplete GDMA punch output from an interrupted attempt.
            with (work / "gdma.log").open("w") as log:
                run = subprocess.run(
                    [exe], cwd=work, input=deck, text=True, stdout=log, stderr=subprocess.STDOUT
                )
            if run.returncode or not result.is_file() or "Finished at" not in (work / "gdma.log").read_text():
                raise RuntimeError(f"GDMA failed; see {work}/gdma.log")
        labels, x, q, d, quad = thole.read_mps(result)
        if not np.array_equal(labels, sym) or not np.allclose(x, xyz, atol=2e-5, rtol=0):
            raise ValueError(f"{state} GDMA sites differ from the reference geometry")
        dq = float(q.sum() - charge)
        error = float(np.linalg.norm((q @ x + d.sum(0)) / thole.BOHR - dipole))
        if not marker.exists():
            _write_result(marker, {"mps_sha256": file_hash(result)})
        if abs(dq) < 1e-4 and error <= 0.008:
            return (x, q - dq / len(q), d, quad), dict(
                radial=radial, lebedev=angular, charge_error_e=dq, dipole_error_e_bohr=error
            )
    raise ValueError(f"{state} GDMA charge/dipole validation failed after three quadratures")


def topology(h5, elements, reference_xyz):
    offsets = h5["topology/molecule_offset"][:]
    n = len(elements)
    if not np.array_equal(offsets, np.arange(len(h5["topology/molecule_id"]) + 1) * n):
        raise ValueError("gdma-thole requires a box of identical molecules")
    labels = h5["topology/element"].asstr()[:].reshape(-1, n)
    if not np.all(labels == elements):
        raise ValueError("MD and FCHK element ordering differs")
    if unknown := set(elements) - thole.BASE.keys():
        raise ValueError(f"missing atomic polarizabilities for {sorted(unknown)}")
    bonds = np.sort(h5["topology/bonds"][:], axis=1)
    if np.any(bonds < 0) or np.any(bonds >= offsets[-1]) or np.any(bonds[:, 0] // n != bonds[:, 1] // n):
        raise ValueError("invalid or intermolecular bonds in site-DOS topology")
    tables = [set(map(tuple, bonds[bonds[:, 0] // n == i] % n)) for i in range(len(labels))]
    if any(t != tables[0] for t in tables):
        raise ValueError("molecular topologies differ across the simulation box")
    radii = np.array([RADII[s] for s in elements])
    distance = np.linalg.norm(reference_xyz[:, None] - reference_xyz[None, :], axis=-1)
    chemical = set(zip(*np.where(np.triu(distance < 1.22 * (radii[:, None] + radii[None, :]), k=1))))
    if not chemical or not chemical <= tables[0]:
        raise ValueError("reference atom ordering or chemical bonds disagree with HDF5 topology")
    return np.array(sorted(chemical))


def prepare(settings, archive, out, exe):
    refs = {s: reference(settings[key], charge) for s, (key, charge) in STATES.items()}
    sym, xyz = refs["neu"][:2]
    if any(not np.array_equal(ref[0], sym) for ref in refs.values()):
        raise ValueError("atom order must match in all three reference states")
    edges = topology(archive, sym, xyz)
    anchors = thole.choose_anchors((sym, xyz), edges)
    al0 = np.array([thole.BASE[s] for s in sym])
    work = out / "gdma"
    work.mkdir(exist_ok=True)
    params = {"anchors": anchors, "elements": sym}
    fits = {}
    gas = {}
    roots = list(settings.get("checkpoint-dirs", []))
    roots.extend(Path(settings["input"]).parent / f"frame{int(i):04d}" / "qc/one-mol"
                 for i in archive["frames/id"][:])
    checkpoints = CheckpointPool(settings, roots)
    with ThreadPoolExecutor(max_workers=min(settings["gdma-workers"], len(STATES))) as pool:
        jobs = {
            s: pool.submit(multipole_state, s, settings[key], refs[s], exe, work)
            for s, (key, _) in STATES.items()
        }
        for s, (_, charge) in STATES.items():
            atoms = [(str(el), pos.tolist()) for el, pos in zip(sym, refs[s][1], strict=True)]
            scf = checkpoints.point(atoms, out / "gas" / s, charge=charge, spin=abs(charge))
            gas[s] = {
                "state": s,
                "charge": charge,
                "converged": scf["converged"],
                "energy_Eh": scf["energy_hartree"],
                "scf_reused": scf["reused"],
                "checkpoint_source": scf.get("checkpoint_source", scf["checkpoint"]),
            }
        for s in STATES:
            (x, q, d, quad), report = jobs[s].result()
            axes = thole.axes(x, anchors)
            scale, tensor = thole.fit(x, al0, refs[s][3])
            params.update(
                {
                    s + "_q": q,
                    s + "_d": np.einsum("aji,aj->ai", axes, d),
                    s + "_Q": axes.swapaxes(-2, -1) @ quad @ axes,
                    s + "_alpha": al0 * scale,
                }
            )
            fits[s] = dict(
                report,
                scale=scale,
                fitted_tensor_A3=tensor.tolist(),
                target_tensor_A3=refs[s][3].tolist(),
            )
    _write_result(out / "polarizability-fit.json", fits)
    np.savez_compressed(out / "sites.npz", edges=edges, **params)
    return gas


def compute(settings, h5, frames, ids, out, exe):
    from .resources import gpu_tokens

    gas = prepare(settings, h5, out, exe)
    for s in gas:
        _write_result(out / f"{s}.json", gas[s])
    # Each worker owns a disjoint subset of (frame, molecule) and its own files.
    devices = gpu_tokens(settings["gpu-count"], os.environ.get("CUDA_VISIBLE_DEVICES"))
    devices = devices[: len(frames) * len(ids)] or [None]
    workers = len(devices)

    def calculate(shard):
        device = devices[shard]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device or "")
        threads = str(min(settings["threads"], max(1, settings["cpu-cores"] // workers)))
        env.update(OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads)
        job = dict(
            settings=settings,
            frames=frames,
            ids=ids,
            out=str(out),
            shard=shard,
            workers=workers,
            gpu=device is not None,
        )
        proc = subprocess.run(
            [sys.executable, "-m", "cube.dos.site_worker"], input=json.dumps(job), env=env, text=True
        )
        if proc.returncode:
            raise RuntimeError(f"site-energy worker {shard} failed (device {device})")
        return out / f"environment-{shard}.csv"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return gas, list(pool.map(calculate, range(workers)))
