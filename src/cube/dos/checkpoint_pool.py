"""Reuse verified Cube vacuum SCF results by geometry, model and electronic state."""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
import errno
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import warnings

from cube.quantum.cli import _write_result
from cube.quantum.geometry import normalize_atoms
from cube.workflow.control import scf_config
from cube.workflow.dimers import file_hash, fingerprint
from cube.workflow.scf import run_single_point

MOLECULAR_MODES = ("monomer-orbitals", "vertical-dscf")


def _key(atoms, cfg, charge, spin):
    geometry = [
        (element.strip().lower(), tuple(x or 0.0 for x in pos))
        for element, pos in normalize_atoms(atoms)
    ]
    model = [str(cfg[k]).strip().lower() for k in ("unit", "xc", "basis", "auxbasis")]
    return fingerprint(
        [
            geometry,
            model,
            cfg["grid_level"],
            cfg["conv_tol"],
            cfg["max_cycle"],
            charge,
            spin,
        ]
    )


def _record_key(record):
    request = record["request"]
    if (
        record.get("status") != "completed"
        or record.get("converged") is not True
        or request.get("environment", "vacuum") != "vacuum"
        or "embedding_fingerprint" in request
        or record.get("environment", "vacuum") != "vacuum"
        or record.get("qm_mm_vdw_included")
        or record.get("fingerprint") != fingerprint(request)
        or (request["charge"], request["spin_2s"])
        != (record["charge"], record["spin_2s"])
    ):
        return None
    return _key(
        request["atoms"], request["settings"], request["charge"], request["spin_2s"]
    )


def _sibling(status, ext):
    return status.with_name(status.name.removesuffix(".status.json") + ext)


def _verified(status, expected_key):
    """Read the paired file at its current location, including relocated archives."""
    from pyscf.scf import chkfile

    rec = json.loads(status.read_text())
    if _record_key(rec) != expected_key:
        return None
    chk = _sibling(status, ".chk")
    if not chk.is_file() or file_hash(chk) != rec["checkpoint_sha256"]:
        return None
    mol = chkfile.load_mol(str(chk))
    import numpy as np

    atoms = rec["request"]["atoms"]
    if [mol.atom_symbol(i).lower() for i in range(mol.natm)] != [
        a[0].lower() for a in atoms
    ] or not np.allclose(
        mol.atom_coords(unit="Angstrom"), [a[1] for a in atoms], rtol=0, atol=1e-9
    ):
        return None
    energy = float(chkfile.load(str(chk), "scf/e_tot"))
    if (
        (mol.charge, mol.spin) != (rec["charge"], rec["spin_2s"])
        or not math.isfinite(energy)
        or energy != rec["energy_hartree"]
    ):
        return None
    return dict(rec, checkpoint=str(chk), energy_hartree=energy, reused=True)


@contextmanager
def output_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"DOS output is in use: {directory}") from exc
        yield
    finally:
        os.close(fd)


def complete_outputs(directory, old, *, repair_qc):
    """Missing tracked SCF files can be regenerated. Changed published results are errors."""
    missing_qc = False
    for relative, expected in old["output_sha256"].items():
        path = directory / relative
        if (
            repair_qc
            and not path.exists()
            and relative.endswith((".chk", ".status.json", ".log"))
        ):
            missing_qc = True
        elif not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"missing or changed DOS output: {path}")
    return not missing_qc


class CheckpointPool:
    def __init__(self, settings, directories):
        self.settings = settings
        self.cfg = asdict(scf_config(settings))
        self.counts = {"computed": 0, "reused": 0}
        self.index = defaultdict(list)
        seen = set()
        for root in dict.fromkeys(map(Path, directories)):
            for path in sorted(root.rglob("*.status.json")):
                if path in seen:
                    continue
                seen.add(path)
                try:
                    key = _record_key(json.loads(path.read_text()))
                except (KeyError, TypeError, ValueError, FileNotFoundError):
                    continue
                if key is not None:
                    self.index[key].append(path)

    def point(self, atoms, prefix, *, charge=0, spin=0):
        prefix = Path(prefix).resolve()
        prefix.parent.mkdir(parents=True, exist_ok=True)
        status = Path(str(prefix) + ".status.json")
        target = Path(str(prefix) + ".chk")
        key = _key(atoms, self.cfg, charge, spin)
        candidates = self.index.get(key, ())
        for path in dict.fromkeys(
            ([status] if status.is_file() else []) + list(candidates)
        ):
            try:
                rec = _verified(path, key)
            except (KeyError, TypeError, ValueError, OSError):
                rec = None
            if rec is None:
                if path in candidates:
                    warnings.warn(
                        f"Ignoring incomplete or changed SCF checkpoint: {path}"
                    )
                continue
            if path != status:
                # Keep a self-contained DOS result without duplicating same-volume orbital data.
                with tempfile.TemporaryDirectory(dir=prefix.parent) as tmp:
                    staged = Path(tmp) / "import.chk"
                    try:
                        os.link(rec["checkpoint"], staged)
                    except OSError as exc:
                        if exc.errno not in (
                            errno.EXDEV,
                            errno.EOPNOTSUPP,
                            errno.EPERM,
                            errno.EMLINK,
                        ):
                            raise
                        shutil.copyfile(rec["checkpoint"], staged)
                    if file_hash(staged) != rec["checkpoint_sha256"]:
                        raise ValueError(f"checkpoint changed during import: {path}")
                    os.replace(staged, target)
                rec.update(
                    checkpoint_source=rec["checkpoint"],
                    checkpoint=str(target),
                    log=None,
                )
                _write_result(status, rec)
            self.counts["reused"] += 1
            return rec

        # Fresh work uses Cube's usual progress log. Recover into a new file so a
        # partial result cannot modify a checkpoint linked into a different run.
        log = Path(str(prefix) + ".log")
        if any(p.exists() for p in (status, target, log)):
            with tempfile.TemporaryDirectory(dir=prefix.parent) as tmp:
                rec = run_single_point(
                    atoms, self.settings, Path(tmp) / "scf", charge=charge, spin=spin
                )
                os.replace(rec["checkpoint"], target)
                os.replace(rec["log"], log)
                rec.update(checkpoint=str(target), log=str(log))
                _write_result(status, rec)
        else:
            rec = run_single_point(
                atoms, self.settings, prefix, charge=charge, spin=spin
            )
        self.index[key].append(status)
        self.counts["computed"] += 1
        return rec
