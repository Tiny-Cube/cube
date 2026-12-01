"""Global limits, scheduling, and dispatch through the Wren CLI."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from wren.workflow.control import load_input
from wren.workflow.molecular_jobs import _run_batch
from wren.workflow import resources


class DeviceSourceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "input"
        for name in ("a", "b", "c"):
            (self.root / (name + ".xyz")).write_text("2\nH2\nH 0 0 0\nH 0 0 .74\n")
        self.qc = "$one-mol\ndo=1\nqc-engine=gpu-pyscf\ngpu-count=2\nthreads=2\nmax-memory-mb=1000\nxyz=a.xyz,b.xyz,c.xyz\n$end\n"
        self.budget = "$device_source\ntotal_cpu=4\ntotal_gpu=2\ntotal_mem=2GB\n$end\n"

    def plan(self, text):
        self.path.write_text(text)
        return load_input(self.path).plan()

    def test_fields_and_routing(self):
        plan = self.plan(self.budget + self.qc)
        self.assertEqual(plan["tasks"], ["one-mol"])
        self.assertEqual(
            plan["resource_requests"]["one-mol"], dict(cpu=4, gpu=2, mem_mb=2000)
        )
        self.assertEqual(
            resources.normalize({"total_mem": "1.5GiB"}), {"total_mem": 1610}
        )
        for field, value in [
            ("total_cpu", "0"),
            ("total_gpu", "-1"),
            ("total_mem", "1"),
            ("total_mem", "NaN GB"),
        ]:
            with self.assertRaises(ValueError):
                resources.normalize({field: value})

    def test_no_double_count_of_sequential_stages(self):
        config = dict(
            threads=2,
            **{"qc-engine": "gpu-pyscf", "gpu-count": 2, "max-memory-mb": 1000},
        )
        stages = dict.fromkeys(["one-mol", "two-mol"], config)
        limits = resources.normalize(
            dict(total_cpu="4", total_gpu="2", total_mem="2 GB")
        )
        resources.check(limits, resources.allocations(stages, list(stages)))

    def test_preflight_rejects_each_overallocation(self):
        for old, new, field in [
            ("cpu=4", "cpu=3", "total_cpu"),
            ("gpu=2", "gpu=1", "total_gpu"),
            ("2GB", "1999MB", "total_mem"),
        ]:
            with self.assertRaisesRegex(ValueError, field):
                self.plan(self.budget.replace(old, new) + self.qc)
        with self.assertRaisesRegex(ValueError, "cpu-cores"):
            self.plan(
                self.budget + self.qc.replace("threads=2", "threads=2\ncpu-cores=3")
            )
        with self.assertRaisesRegex(ValueError, "gpu-count"):
            self.plan(self.qc.replace("gpu-pyscf", "pyscf"))
        plan = self.plan(
            self.budget
            + self.qc.replace("do=1", "do=0").replace("gpu-count=2", "gpu-count=10")
        )
        self.assertFalse(plan["tasks"])

    def test_worker_shards_respect_inherited_ids(self):
        plan = self.plan(self.budget + self.qc)
        settings = plan["sections"]["one-mol"]
        assignments = {}

        def worker(argv, *, input, env, text):
            job = json.loads(input)
            ids = [r["id"] for r in job["items"]]
            assignments[env["CUDA_VISIBLE_DEVICES"]] = (job["cpus"], ids)
            Path(argv[-1]).write_text(json.dumps(ids))
            return subprocess.CompletedProcess(argv, 0)

        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-x,GPU-y"),
            patch("wren.dos.resources.available_cpus", return_value=[4, 5, 8, 9]),
            patch("subprocess.run", side_effect=worker),
        ):
            self.assertEqual(
                _run_batch("monomer", [{"id": i} for i in range(5)], settings, False),
                list(range(5)),
            )
        self.assertEqual(
            assignments, {"GPU-x": ([4, 5], [0, 2, 4]), "GPU-y": ([8, 9], [1, 3])}
        )

    def test_slurm_budget_and_gpu_mask(self):
        needed = {"one-mol": dict(cpu=4, gpu=2, mem_mb=2000)}
        with (
            patch.dict(
                os.environ,
                {
                    "SLURM_JOB_ID": "11",
                    "SLURM_CPUS_PER_TASK": "4",
                    "SLURM_MEM_PER_NODE": "4096",
                    "CUDA_VISIBLE_DEVICES": "3,6",
                },
                clear=True,
            ),
            patch(
                "wren.workflow.resources.available_cpus", return_value=list(range(8))
            ),
        ):
            env = resources.runtime(
                dict(total_cpu=64, total_gpu=8, total_mem=256000), needed
            )
            self.assertEqual(env["gpu_devices"], ["3", "6"])
            self.assertEqual(env["cpu_ids"], [0, 1, 2, 3])
            self.assertLessEqual(env["limits"]["total_mem"], 4295)
            with self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"):
                resources.runtime({}, {"dos": dict(cpu=1, gpu=3, mem_mb=0)})
            with self.assertRaisesRegex(ValueError, "total_cpu"):
                resources.runtime({}, {"dos": dict(cpu=5, gpu=0, mem_mb=0)})

    @unittest.skipUnless(
        hasattr(os, "sched_getaffinity") and len(resources.available_cpus()) >= 2,
        "needs two logical CPUs",
    )
    def test_cpu_parallel_cli_and_resume(self):
        try:
            import pyscf
        except ImportError:
            self.skipTest("CPU PySCF unavailable")
        self.path.write_text(
            self.budget.replace("2GB", "3GB")
            + self.qc.replace("gpu-pyscf", "pyscf")
            .replace("gpu-count=2", "gpu-count=0\ncpu-cores=2")
            .replace("threads=2", "threads=1\nmethod=hf\nbasis-set=sto-3g")
        )
        cmd = [sys.executable, "-m", "wren.workflow", str(self.path)]

        def run(args):
            p = subprocess.run(cmd + args, text=True, capture_output=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            return json.loads((self.root / "cube-results/workflow.json").read_text())

        report = run([])
        self.assertFalse(report["resources"]["gpu_devices"])
        results = report["tasks"]["one-mol"]["outputs"]
        self.assertEqual(list(results), ["a", "b", "c"])
        self.assertEqual(len({tuple(r["worker_cpus"]) for r in results.values()}), 2)
        self.assertLess(
            max(r["energy_hartree"] for r in results.values())
            - min(r["energy_hartree"] for r in results.values()),
            1e-10,
        )
        self.assertTrue(
            all(
                r["reused"]
                for r in run(["--resume"])["tasks"]["one-mol"]["outputs"].values()
            )
        )
