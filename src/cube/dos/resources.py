"""Apply DOS job limits inside a child process before loading numerical libraries."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def available_cpus():
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def gpu_tokens(count, mask):
    if count == 0:
        return []
    if mask is None:
        return [str(i) for i in range(count)]
    tokens = [s.strip() for s in mask.split(",") if s.strip()]
    if "-1" in tokens:
        tokens = tokens[: tokens.index("-1")]
    if len(tokens) < count or len(set(tokens)) != len(tokens):
        raise ValueError(f"gpu-count={count} exceeds or conflicts with CUDA_VISIBLE_DEVICES={mask!r}")
    return tokens[:count]


def launch(settings, resume):
    count = settings.get("cpu-cores")
    cpus = available_cpus()
    if count is not None and count > len(cpus):
        raise ValueError(f"cpu-cores={count}, but only {len(cpus)} logical CPUs are available")
    if count is not None and not hasattr(os, "sched_setaffinity"):
        raise ValueError("enforcing cpu-cores requires Linux CPU affinity")
    env = dict(os.environ)
    if "gpu-count" in settings:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(
            gpu_tokens(settings["gpu-count"], env.get("CUDA_VISIBLE_DEVICES"))
        )
    if count is not None:
        threads = str(min(count, settings.get("threads", count)))
        env.update(
            OMP_NUM_THREADS=threads,
            MKL_NUM_THREADS=threads,
            OPENBLAS_NUM_THREADS=threads,
            NUMEXPR_NUM_THREADS=threads,
            BLIS_NUM_THREADS=threads,
        )
    # Include a source checkout when the entry point is the repository launcher.
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH", "")]
    )
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "result.json"
        proc = subprocess.run(
            [sys.executable, "-m", "cube.dos.resources", str(result)],
            input=json.dumps([settings, resume, cpus[:count]]),
            text=True,
            env=env,
        )
        if proc.returncode:
            raise RuntimeError(
                result.read_text() if result.is_file() else f"DOS worker exited with {proc.returncode}"
            )
        return json.loads(result.read_text())


def main():
    result = Path(sys.argv[1])
    try:
        settings, resume, cpus = json.load(sys.stdin)
        if "cpu-cores" in settings:
            os.sched_setaffinity(0, cpus)
        if settings.get("gpu-count", 0):
            import cupy

            available = cupy.cuda.runtime.getDeviceCount()
            if available < settings["gpu-count"]:
                raise ValueError(f"requested {settings['gpu-count']} GPUs, CUDA exposes {available}")
        from .runner import _run

        result.write_text(json.dumps(_run(settings, resume=resume), allow_nan=False))
    except Exception as exc:
        result.write_text(f"{type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
