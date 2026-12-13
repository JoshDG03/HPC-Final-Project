"""Single-configuration MPI worker. Start with mpiexec -n N python -m hpc.mpi_worker config.json."""

import argparse
import json
import os
import sys
from pathlib import Path

# Set these before importing NumPy or loading the native library on each rank.
THREAD_LIMITS = {
    "OMP_NUM_THREADS": "1",
    "OMP_DYNAMIC": "FALSE",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}
os.environ.update(THREAD_LIMITS)

import numpy as np
from mpi4py import MPI

from hpc.native import Cpu

TOLERANCE = 1e-9
PARAMETERS = ("median", "mean", "scale", "weights")


def partition(rows, workers, width=1):
    """Return per-rank counts and starting offsets in elements of MPI.DOUBLE."""
    if rows < 0 or workers < 1 or width < 1:
        raise ValueError("Invalid matrix partition dimensions")
    if rows * width > np.iinfo(np.int32).max:
        raise ValueError("Batch exceeds this worker's portable MPI count range")
    each, extra = divmod(rows, workers)
    counts = [(each + (rank < extra)) * width for rank in range(workers)]
    displacements = [0]
    for count in counts[:-1]:
        displacements.append(displacements[-1] + count)
    return counts, displacements


def root_action(comm, function):
    """Deliver root-side errors to every rank before entering the next collective."""
    result, error = None, None
    if comm.rank == 0:
        try:
            result = function()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    error = comm.bcast(error, root=0)
    if error:
        raise RuntimeError(error)
    return result


def broadcast_model(comm, root_model, width):
    """Four vectors and a scalar, sent once in one contiguous float64 buffer."""
    values = np.empty(4 * width + 1, dtype=np.float64)
    if comm.rank == 0:
        for i, name in enumerate(PARAMETERS):
            values[i * width : (i + 1) * width] = root_model[name]
        values[-1] = root_model["intercept"]
    comm.Bcast([values, MPI.DOUBLE], root=0)
    model = {k: values[i * width : (i + 1) * width] for i, k in enumerate(PARAMETERS)}
    model["intercept"] = float(values[-1])
    return model


def cpu(raw, model):
    return Cpu(raw, *[model[key] for key in PARAMETERS], model["intercept"], threads=0)


class DistributedBatch:
    """Input and gathered scores live on rank 0. Other buffers are rank-local."""

    def __init__(self, comm, root_input, rows, width, model):
        self.comm = comm
        row_counts, row_starts = partition(rows, comm.size)
        self.element_counts, self.element_starts = partition(rows, comm.size, width)
        self.local = np.empty((row_counts[comm.rank], width), dtype=np.float64)
        self.engine = cpu(self.local, model)
        self.input = self.output = self.scores = self.predictions = None
        if comm.rank == 0:
            self.scores = np.empty(rows, dtype=np.float64)
            self.predictions = np.empty(rows, dtype=np.bool_)
            self.input = [root_input, self.element_counts, self.element_starts, MPI.DOUBLE]
            self.output = [self.scores, row_counts, row_starts, MPI.DOUBLE]

    def run(self):
        self.comm.Scatterv(self.input, self.local, root=0)
        local_scores = self.engine.run()
        self.comm.Gatherv(local_scores, self.output, root=0)
        if self.comm.rank == 0:
            np.greater_equal(self.scores, .5, out=self.predictions)
        return self.scores

    def gather_transformed(self, shape):
        transformed = recv = None
        if self.comm.rank == 0:
            transformed = np.empty(shape, dtype=np.float64)
            recv = [transformed, self.element_counts, self.element_starts, MPI.DOUBLE]
        self.comm.Gatherv(self.engine.transformed, recv, root=0)
        return transformed

    def elapsed(self, repeats):
        self.comm.Barrier()
        start = MPI.Wtime()
        for _ in range(repeats):
            self.run()
        duration = MPI.Wtime() - start
        # Compare local intervals, which do not require synchronized rank clocks.
        return self.comm.reduce(duration, op=MPI.MAX, root=0)


def validate(comm, batch, root_input, model, shape, scope):
    scores = batch.run()
    gathered = batch.gather_transformed(shape)

    def compare():
        from hpc.reference import labels, probabilities, transform

        sequential = cpu(root_input, model)
        seq_scores = sequential.run()
        ref_scores = probabilities(root_input, model)
        z_diff = np.abs(gathered - transform(root_input, model))
        transform_error = float(z_diff.max(initial=0))
        if not np.isfinite(z_diff).all() or transform_error > TOLERANCE:
            raise ValueError(f"MPI transformed features disagree with reference (max {transform_error})")
        comparisons = []
        for name, expected in (("reference", ref_scores), ("sequential", seq_scores)):
            diff = np.abs(scores - expected)
            valid = np.isfinite(diff)
            row = {
                "scope": scope, "rows": shape[0], "atol": TOLERANCE, "comparator": name,
                "max_abs_diff": float(diff.max(initial=0)) if valid.all() else None,
                "outside_tolerance": int(np.count_nonzero(~valid | (diff > TOLERANCE))),
                "label_mismatches": int(np.count_nonzero(batch.predictions != labels(expected))),
                "transformed_vs_reference_max_abs_diff": transform_error,
            }
            if row["outside_tolerance"] or row["label_mismatches"]:
                raise ValueError(f"MPI validation failed: {row}")
            comparisons.append(row)
        return comparisons

    return root_action(comm, compare)


def placement(comm):
    import psutil

    try:
        cpus = psutil.Process().cpu_affinity()
    except (AttributeError, NotImplementedError, psutil.Error):
        cpus = None
    entries = comm.gather((MPI.Get_processor_name(), cpus), root=0)
    if comm.rank == 0:
        # Publish distinct host aliases without disclosing personal network names.
        hosts = list(dict.fromkeys(host for host, _ in entries))
        return {
            "actual_ranks": comm.size, "host_count": len(hosts), "thread_limits": THREAD_LIMITS,
            "rank_placement": [{"rank": rank, "node": hosts.index(host), "allowed_logical_cpus": cpus}
                               for rank, (host, cpus) in enumerate(entries)],
            "mpi_library": MPI.Get_library_version().strip(),
            "mpi_wtick_s": MPI.Wtick(),
        }


def run_config(comm, path):
    config = comm.bcast(root_action(comm, lambda: json.loads(path.read_text(encoding="utf-8-sig"))))
    n = config["batch"]
    if comm.size != config["workers"] or min(n, config["trials"], config["repeats"]) < 1 or config["warmups"] < 0:
        raise ValueError("Rank count or sampling parameters are invalid")
    def load_root_data():
        from hpc.data import load_prepared
        return load_prepared(config["dataset"])

    root_data = root_action(comm, load_root_data)
    model, raw = None, None
    if comm.rank == 0:
        model, raw, _ = root_data
    total, width = comm.bcast(raw.shape if comm.rank == 0 else None)
    if n > total:
        raise ValueError("Batch exceeds the available test set")
    model = broadcast_model(comm, model, width)
    where = placement(comm)
    full = DistributedBatch(comm, raw, total, width, model)
    full_check = validate(comm, full, raw, model, (total, width), "full")
    del full
    part = raw[:n] if comm.rank == 0 else None
    batch = DistributedBatch(comm, part, n, width, model)
    batch_check = validate(comm, batch, part, model, (n, width), "batch")
    for _ in range(config["warmups"]):
        batch.run()
    trials = []
    repeats = config["repeats"]
    for i in range(1, config["trials"] + 1):
        latency = batch.elapsed(1)
        throughput = batch.elapsed(repeats) if repeats > 1 else latency
        if comm.rank == 0:
            trials.append({"trial": i, "latency_s": latency, "throughput_s": throughput, "repeats": repeats})
    if comm.rank == 0:
        output = Path(config["output"])
        output.mkdir(parents=True, exist_ok=True)
        document = {"validation": full_check + batch_check, "trials": trials, "placement": where}
        target = output / "result.json"
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(target)


def self_test(comm):
    # The first record is a threshold tie after imputation. Other rows exercise
    # both extreme logits and preserve a distinctive, nonmonotonic output order.
    raw = np.array([[np.nan, 3.], [1e4, 4.], [-1e4, np.inf], [2., 2.], [-1., 3.]])
    model = {"median": [0, 3], "mean": [0, 3], "scale": [1, 1], "weights": [1, 0.5], "intercept": 0}
    model = broadcast_model(comm, model if comm.rank == 0 else None, raw.shape[1])
    checks = []
    for n in (1, 5):
        part = raw[:n] if comm.rank == 0 else None
        batch = DistributedBatch(comm, part, n, raw.shape[1], model)
        check = validate(comm, batch, part, model, (n, raw.shape[1]), "fixture")
        if comm.rank == 0:
            checks.extend(check)
        def check_known():
            expected = np.array([.5, 1., 0., 1 / (1 + np.exp(-1.5)), 1 / (1 + np.exp(1.))])
            np.testing.assert_allclose(batch.scores, expected[:n], rtol=0, atol=TOLERANCE)
            np.testing.assert_array_equal(batch.predictions, np.array([1, 1, 0, 1, 0])[:n])
        root_action(comm, check_known)
    location = placement(comm)
    if comm.rank == 0:
        print(json.dumps({"synthetic_self_test": checks, "placement": location}, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args_group = parser.add_mutually_exclusive_group(required=True)
    args_group.add_argument("config", nargs="?", type=Path)
    args_group.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    try:
        if args.self_test:
            self_test(comm)
        else:
            run_config(comm, args.config)
    except Exception as exc:
        # A native or MPI error can occur between collectives on only one
        # process. Abort the whole communicator so its peers cannot hang.
        print(f"MPI worker rank {comm.rank} failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        comm.Abort(1)


if __name__ == "__main__":
    main()
