"""Exercise one-mol -> DOS reuse with actual molecular SCFs and checkpoint files."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wren.dos.control import normalize


@unittest.skipUnless(importlib.util.find_spec("pyscf"), "PySCF required")
class DosCheckpointReuseTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.xyz = self.root / "h2.xyz"
        self.xyz.write_text("2\nH2\nH 0 0 0\nH .75 0 0\n")
        self.qc = {
            "method": "hf",
            "basis-set": "sto-3g",
            "auxbasis": "weigend",
            "threads": 1,
            "conv-tol": 1e-10,
        }
        self.control = self.root / "input"

    def config(self, mode, output, **kwargs):
        return normalize(
            dict(self.qc, mode=mode, xyz="h2.xyz", output=output, **kwargs), self.root
        )

    def one(self):
        from wren.workflow.cli import main

        self.control.write_text(
            "$one-mol\ndo=1\nxyz=h2.xyz\noutput=custom\n"
            + "".join(f"{k}={v}\n" for k, v in self.qc.items())
            + "$end\n"
        )
        self.assertEqual(main([str(self.control)]), 0)

    def test_combined_custom_output_then_standalone_missing_charge_only(self):
        from wren.dos.runner import run
        from wren.workflow.cli import main
        import numpy as np

        common = "".join(f"{k}={v}\n" for k, v in self.qc.items())
        self.control.write_text(
            "$one-mol\ndo=1\nxyz=h2.xyz\noutput=custom\n"
            + common
            + "$end\n$dos\ndo=1\nxyz=h2.xyz\noutput=spectrum\n"
            + common
            + "$end\n"
        )
        with patch(
            "wren.dos.checkpoint_pool.run_single_point",
            side_effect=AssertionError("duplicate SCF"),
        ):
            self.assertEqual(main([str(self.control)]), 0)
        report = json.loads((self.root / "spectrum/result.json").read_text())
        self.assertEqual(report["scf_checkpoints"], {"computed": 0, "reused": 1})
        self.assertTrue(
            (self.root / "custom/h2.chk").samefile(
                self.root / "spectrum/frame0000/h2.chk"
            )
        )
        first = run(
            self.config("vertical-dscf", "ions", **{"checkpoint-dirs": "custom"})
        )
        self.assertEqual(first["scf_checkpoints"], {"computed": 2, "reused": 1})
        # A moved partial archive can consist of any subset of states.
        ions = self.root / "ions"
        ions.rename(self.root / "moved")
        (self.root / "moved/frame0000/site00000/anion.chk").unlink()
        cfg = self.config(
            "vertical-dscf", "new", **{"checkpoint-dirs": ["moved"], "threads": 2}
        )
        with self.assertWarnsRegex(UserWarning, "Ignoring"):
            next_run = run(cfg)
        self.assertEqual(next_run["scf_checkpoints"], {"computed": 1, "reused": 2})
        for name in ["addition.csv", "removal.csv"]:
            np.testing.assert_allclose(
                np.loadtxt(self.root / "moved" / name, skiprows=1, delimiter=","),
                np.loadtxt(self.root / "new" / name, skiprows=1, delimiter=","),
                atol=1e-10,
            )
        self.assertTrue(run(cfg, resume=True)["reused"])

    def test_resume_interrupted_then_replace_missing_local_state(self):
        from wren.dos.runner import run
        from wren.workflow.scf import run_single_point

        cfg = self.config("vertical-dscf", "partial")

        def interrupt(atoms, settings, prefix, **kwargs):
            if kwargs["charge"] == -1:
                raise RuntimeError("simulated interruption")
            return run_single_point(atoms, settings, prefix, **kwargs)

        with patch("wren.dos.checkpoint_pool.run_single_point", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                run(cfg)
        recovered = run(cfg, resume=True)
        self.assertEqual(recovered["scf_checkpoints"], {"computed": 1, "reused": 2})
        (self.root / "partial/frame0000/site00000/cation.chk").unlink()
        self.assertEqual(
            run(cfg, resume=True)["scf_checkpoints"], {"computed": 1, "reused": 2}
        )

    def test_geometry_parameters_and_corruption_are_misses(self):
        from wren.dos.runner import run

        self.one()
        base = {"checkpoint-dirs": "custom"}
        self.xyz.write_text("2\n\nH 0 0 0\nH .76 0 0\n")
        self.assertEqual(
            run(self.config("monomer-orbitals", "geometry", **base))["scf_checkpoints"][
                "computed"
            ],
            1,
        )
        self.xyz.write_text("2\n\nH 0 0 0\nH .75 0 0\n")
        self.assertEqual(
            run(
                self.config(
                    "monomer-orbitals", "tolerance", **base, **{"conv-tol": 1e-9}
                )
            )["scf_checkpoints"]["computed"],
            1,
        )
        (self.root / "custom/h2.chk").write_bytes(b"corrupt original")
        with self.assertWarnsRegex(UserWarning, "Ignoring"):
            self.assertEqual(
                run(self.config("monomer-orbitals", "corrupt", **base))[
                    "scf_checkpoints"
                ]["computed"],
                1,
            )
        self.assertEqual(
            (self.root / "custom/h2.chk").read_bytes(), b"corrupt original"
        )

    def test_legacy_manifest_default_discovery_and_partial_molecule_coverage(self):
        from wren.workflow.cli import main

        records = [
            dict(
                id=label,
                elements=["H", "H"],
                coordinates_angstrom=[[0, 0, 0], [length, 0, 0]],
            )
            for label, length in [("A", 0.7), ("B", 0.8)]
        ]
        (self.root / "frame.json").write_text(
            json.dumps(
                dict(
                    schema="cube-dimers-1",
                    coordinate_unit="Angstrom",
                    frame=9,
                    monomers=records,
                    dimers=[],
                )
            )
        )
        args = "input=frame.json\n" + "".join(f"{k}={v}\n" for k, v in self.qc.items())
        self.control.write_text("$one-mol\ndo=1\nmolecules=A\n" + args + "$end\n")
        self.assertEqual(main([str(self.control)]), 0)
        self.control.write_text("$dos\ndo=1\noutput=other\n" + args + "$end\n")
        self.assertEqual(main([str(self.control)]), 0)
        result = json.loads((self.root / "other/result.json").read_text())
        self.assertEqual(result["scf_checkpoints"], {"computed": 1, "reused": 1})
