"""Exercise actual vector collectives and compiled per-rank inference."""

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(
    shutil.which("mpiexec") is None or importlib.util.find_spec("mpi4py") is None,
    reason="The MPI integration test requires mpiexec and mpi4py",
)
def test_mpi_uneven_empty_ranks_and_order():
    result = subprocess.run(
        ["mpiexec", "-n", "4", sys.executable, "-m", "hpc.mpi_worker", "--self-test"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=100,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["placement"]["actual_ranks"] == 4
    checks = report["synthetic_self_test"]
    assert {(row["rows"], row["comparator"]) for row in checks} == {
        (1, "reference"), (1, "sequential"), (5, "reference"), (5, "sequential")
    }
    for row in checks:
        assert row["outside_tolerance"] == row["label_mismatches"] == 0
        assert row["max_abs_diff"] <= 1e-9
        assert row["transformed_vs_reference_max_abs_diff"] <= 1e-9
