"""Run checked, checkpointed inference experiments from the repository root."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
from time import perf_counter_ns

# One native thread per MPI rank; OpenMP explicitly sets its requested team.
THREAD_ENV = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                               "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
THREAD_ENV.update(OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE")
os.environ.update(THREAD_ENV)

import numpy as np
import psutil
from . import data, reference
from .native import Cpu, Gpu

TOLERANCE = 1e-9
CONFIG_SEED = 5019


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def command_line(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=15, errors="replace")
        return (p.stdout or p.stderr).strip() if p.returncode == 0 else "unavailable"
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"


def environment(host):
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    elif Path("/proc/cpuinfo").exists():
        cpu = next((s.partition(":")[2].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), cpu)
    result = dict(host=host, os=platform.platform(), cpu=cpu, physical_cores=psutil.cpu_count(False),
                  logical_cores=psutil.cpu_count(), ram_bytes=psutil.virtual_memory().total,
                  python=platform.python_version(), architecture=platform.machine(), thread_environment=THREAD_ENV,
                  gxx=command_line(["g++", "-dumpfullversion"]), mpi_launcher=shutil.which("mpiexec") is not None,
                  gpu=command_line(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                                    "--format=csv,noheader"]), nvcc=command_line(["nvcc", "--version"]),
                  packages={})
    for package in ("numpy", "scipy", "scikit-learn", "threadpoolctl", "matplotlib", "mpi4py", "psutil", "pytest"):
        try:
            result["packages"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return result


def configurations(total, cores, backends, trials):
    batches = sorted({n for n in (1, 256, 4096, total) if n <= total})
    workers = [w for w in (1, 2, 4, 8, 16) if w <= cores]
    configs = []

    def add(backend, batch, workers=1, schedule="none", chunk=0, block=0):
        repeats = 32 if batch == 1 else 8 if batch <= 256 else 1
        configs.append(dict(id=f"{backend}-n{batch}-w{workers}-{schedule}{chunk}-b{block}",
                            backend=backend, batch=batch, workers=workers, schedule=schedule,
                            chunk=chunk, block=block, warmups=3, trials=trials, repeats=repeats))

    for n in batches:
        add("seq", n)
        if "omp" in backends:
            for w in workers:
                add("omp", n, w, "static")
        if "mpi" in backends:
            for w in workers:
                add("mpi", n, w)
        if "cuda" in backends:
            for block in (128, 256, 512):
                add("cuda", n, block=block)
    if "omp" in backends:
        for schedule in ("static", "dynamic", "guided"):
            add("omp", total, workers[-1], schedule, chunk=64)
    random.Random(CONFIG_SEED).shuffle(configs)
    return configs


def check(expected, actual, scope, comparator):
    if expected.shape != actual.shape or not np.all(np.isfinite(actual)):
        raise ValueError(f"{scope} {comparator}: malformed or nonfinite output")
    diff = np.abs(expected - actual)
    result = dict(scope=scope, comparator=comparator, rows=len(actual),
                  max_abs_diff=float(diff.max(initial=0.0)), outside_tolerance=int((diff > TOLERANCE).sum()),
                  label_mismatches=int(np.count_nonzero((expected >= 0.5) != (actual >= 0.5))))
    if result["outside_tolerance"] or result["label_mismatches"]:
        raise ValueError(result)
    return result


def run_in_process(c, x, model, expected, sequential, transformed):
    n = c["batch"]
    args = [model[k] for k in ("median", "mean", "scale", "weights", "intercept")]
    backend = c["backend"]

    def create(raw):
        if backend == "cuda":
            return Gpu(raw, *args, block=c["block"])
        return Cpu(raw, *args, threads=c["workers"] if backend == "omp" else 0,
                   schedule=c["schedule"] if backend == "omp" else "static", chunk=c["chunk"])

    validation = []
    for scope, count in (("full", len(x)), ("batch", n)):
        engine = create(x[:count])
        try:
            prob = engine.run()
            validation.extend((check(expected[:count], prob, scope, "reference"),
                               check(sequential[:count], prob, scope, "sequential")))
            z_error = float(np.max(np.abs(engine.transformed - transformed[:count]), initial=0))
            if not 0 <= z_error <= TOLERANCE:
                raise ValueError(f"Standardized features disagree in {scope}: {z_error}")
            for row in validation[-2:]:
                row["transformed_vs_reference_max_abs_diff"] = z_error
            if backend == "omp" and engine.team_size != c["workers"]:
                raise RuntimeError(f"Requested {c['workers']} OpenMP threads, observed {engine.team_size}")
        finally:
            if backend == "cuda":
                engine.close()

    engine = create(x[:n])
    decisions = np.empty(n, dtype=np.bool_)

    def request():
        np.greater_equal(engine.run(), 0.5, out=decisions)

    observations = []
    try:
        for _ in range(c["warmups"]):
            request()
        for trial in range(1, c["trials"] + 1):
            t0 = perf_counter_ns()
            request()
            elapsed = (perf_counter_ns() - t0) * 1e-9
            row = dict(trial=trial, repeats=c["repeats"], latency_s=elapsed, throughput_s=elapsed,
                       preprocess_s=engine.preprocess_seconds)
            if backend == "cuda":
                row["kernel_s"] = engine.kernel_seconds
            else:
                row["score_s"] = engine.score_seconds
            if c["repeats"] > 1:
                t0 = perf_counter_ns()
                for _ in range(c["repeats"]):
                    request()
                row["throughput_s"] = (perf_counter_ns() - t0) * 1e-9
            observations.append(row)
        placement = dict(actual_workers=engine.team_size if backend == "omp" else 1, host=c["host"])
        return dict(validation=validation, trials=observations, placement=placement)
    finally:
        if backend == "cuda":
            engine.close()


def run(args):
    root = Path(args.run)
    directory = Path(args.dataset)
    if root.is_absolute() or directory.is_absolute():
        raise ValueError("Use repository-relative paths for portable evidence.")
    m, x, y = data.load_prepared(directory)
    env = environment(args.host)
    backends = sorted(set(args.backends.split(",")))
    if "seq" not in backends or set(backends) - {"seq", "omp", "mpi", "cuda"}:
        raise ValueError("Include seq and choose only seq,omp,mpi,cuda.")
    if args.trials < 30:
        raise ValueError("A measured run requires at least 30 observations.")
    configurations_ = configurations(len(y), env["physical_cores"], backends, args.trials)
    frozen = {p.name: sha(p) for p in directory.iterdir() if p.is_file() and p.suffix in (".json", ".npy", ".npz")}
    binaries = {p.name: sha(p) for p in Path("build").glob("*") if p.suffix in (".so", ".dll", ".ptx")}
    files = [Path("hpc") / f for f in ("benchmark.py", "native.py", "mpi_worker.py", "reference.py", "data.py")]
    files += sorted(p for p in Path("native").glob("*") if p.is_file())
    sources = {p.as_posix(): sha(p) for p in files}
    plan = dict(host=args.host, seed=CONFIG_SEED, probability_tolerance=TOLERANCE, datasets=frozen,
                native_binaries=binaries, sources=sources, rows=len(y), features=x.shape[1], configurations=configurations_)
    if (root / "plan.json").exists():
        if read_json(root / "plan.json") != plan or read_json(root / "environment.json") != env:
            raise ValueError("Run inputs, implementation, settings or host changed. Use a new run directory.")
    else:
        write_json(root / "environment.json", env)
        write_json(root / "plan.json", plan)
    expected = reference.probabilities(x, m)
    transformed = reference.transform(x, m)
    base = Cpu(x, *(m[k] for k in ("median", "mean", "scale", "weights", "intercept")))
    sequential = base.run().copy()
    check(expected, sequential, "full", "sequential")
    del base
    quality = reference.quality(y, expected >= 0.5)
    write_json(root / "quality.json", quality)

    def dispatch(c, phase):
        out = root / phase / c["id"]
        if (out / "result.json").exists():
            return
        settings = dict(c, host=args.host, dataset=directory.as_posix(), output=out.as_posix())
        write_json(out / "config.json", settings)
        print(f"{phase} {c['id']}", flush=True)
        if c["backend"] == "mpi":
            cmd = ["mpiexec", "-n", str(c["workers"]), sys.executable, "-m", "hpc.mpi_worker", str(out / "config.json")]
            with (out / "mpi.log").open("w", encoding="utf8") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
        else:
            write_json(out / "result.json", run_in_process(settings, x, m, expected, sequential, transformed))

    for backend in backends:
        pilot = next(c for c in configurations_ if c["backend"] == backend and c["batch"] == min(256, len(y))
                     and c["workers"] <= 2 and (backend != "cuda" or c["block"] == 256))
        dispatch(dict(pilot, warmups=3, trials=3, repeats=1), "pilot")
    for c in configurations_:
        dispatch(c, "configs")
    print(f"Collected {len(configurations_)} configurations in {root.as_posix()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--dataset", default="artifacts")
    parser.add_argument("--backends", default="seq,omp,mpi,cuda")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--host", default="windows-local")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
