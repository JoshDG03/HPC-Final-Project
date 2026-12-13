"""Prepared, reusable ctypes calls. All host arrays are row-major float64.

Cpu/Gpu(raw, median, mean, scale, weights, intercept, ...) retain the input,
own standardized and probability buffers, and do no I/O in run(). run() returns
the same probability array each time. Copy it if keeping an earlier result.
Time run() externally for complete host-to-host latency. Stage times are in
seconds. Gpu is a context manager and its device allocations live until close().
"""
import ctypes as c
from functools import lru_cache
import os
from pathlib import Path

import numpy as np

BUILD = Path(__file__).resolve().parents[1] / "build"
PTR = c.c_void_p
DOUBLE_REF = c.POINTER(c.c_double)
INT_REF = c.POINTER(c.c_int)
_dll_dirs = []


def library_path(kind):
    name = f"hpc_{kind}.dll" if os.name == "nt" else f"libhpc_{kind}.so"
    return BUILD / name


@lru_cache(maxsize=None)
def _library(kind):
    if os.name == "nt":
        paths = ["compiler_dir.txt"]
        if kind == "gpu":
            paths.append("cuda_runtime_dir.txt")
        for file in paths:
            hint = BUILD / file
            if hint.exists():
                directory = hint.read_text(encoding="utf-8-sig").strip()
                _dll_dirs.append(os.add_dll_directory(directory))
    lib = c.CDLL(str(library_path(kind)))
    if kind == "cpu":
        # raw, rows, columns, median, mean, scale, standardized
        preprocess = [PTR, c.c_ssize_t, c.c_int, PTR, PTR, PTR, PTR]
        lib.preprocess_seq.argtypes = preprocess
        lib.preprocess_seq.restype = c.c_double
        lib.cpu_pipeline.argtypes = preprocess + [
            PTR, c.c_double, PTR, c.c_int, c.c_int, c.c_int,
            DOUBLE_REF, DOUBLE_REF, INT_REF,
        ]
        lib.cpu_pipeline.restype = None
    else:
        lib.gpu_create.argtypes = [c.POINTER(PTR), c.c_char_p, c.c_int, c.c_int,
                                   c.c_int, PTR, c.c_double]
        lib.gpu_score.argtypes = [PTR, PTR, PTR, c.POINTER(c.c_float)]
        lib.gpu_destroy.argtypes = [PTR]
        lib.gpu_error.argtypes = [c.c_int]
        lib.gpu_error.restype = c.c_char_p
    return lib


class _Batch:
    def __init__(self, raw, median, mean, scale, weights, intercept):
        self.raw = np.ascontiguousarray(raw, dtype=np.float64)
        if self.raw.ndim != 2:
            raise ValueError("raw batch must be two-dimensional")
        rows, cols = self.raw.shape
        if not 0 < cols <= 2**31 - 1:
            raise ValueError("column count outside supported range")
        self.params = tuple(np.ascontiguousarray(x, dtype=np.float64)
                            for x in (median, mean, scale, weights))
        if any(p.shape != (cols,) or not np.isfinite(p).all() for p in self.params):
            raise ValueError("each parameter vector must have one finite entry per column")
        if (self.params[2] <= 0).any() or not np.isfinite(intercept):
            raise ValueError("scales must be positive and intercept finite")
        self.transformed = np.empty_like(self.raw)
        self.probability = np.empty(rows, dtype=np.float64)
        self._pre_args = (self.raw.ctypes.data, rows, cols, *(p.ctypes.data for p in self.params[:3]),
                          self.transformed.ctypes.data)
        self._cpu = _library("cpu")


class Cpu(_Batch):
    """threads=0 selects the compiled sequential loop; positive counts select OpenMP."""
    def __init__(self, raw, median, mean, scale, weights, intercept,
                 threads=0, schedule="static", chunk=0):
        super().__init__(raw, median, mean, scale, weights, intercept)
        kinds = {"static": 0, "dynamic": 1, "guided": 2}
        if schedule not in kinds or not 0 <= threads < 2**31 or not 0 <= chunk < 2**31:
            raise ValueError("invalid OpenMP settings")
        self._pre, self._score, self._team = c.c_double(), c.c_double(), c.c_int()
        self._args = (*self._pre_args, self.params[3].ctypes.data, intercept,
                      self.probability.ctypes.data, threads, kinds[schedule], chunk,
                      c.byref(self._pre), c.byref(self._score), c.byref(self._team))
        self._call = self._cpu.cpu_pipeline

    def run(self):
        self._call(*self._args)
        return self.probability

    @property
    def preprocess_seconds(self):
        return self._pre.value

    @property
    def score_seconds(self):
        return self._score.value

    @property
    def team_size(self):
        return self._team.value


class Gpu(_Batch):
    """Sequential CPU preprocessing plus CUDA scoring on device zero."""
    def __init__(self, raw, median, mean, scale, weights, intercept, block=256):
        super().__init__(raw, median, mean, scale, weights, intercept)
        rows, cols = self.raw.shape
        if rows > 2**31 - 1 or not 0 < block < 2**31:
            raise ValueError("rows or block outside CUDA launch range")
        self._gpu = _library("gpu")
        self._ptx = (BUILD / "logistic.ptx").read_bytes()
        self._handle, self._ms = PTR(), c.c_float()
        self.preprocess_seconds = 0.0
        try:
            self._check(self._gpu.gpu_create(c.byref(self._handle), self._ptx, rows, cols,
                                             block, self.params[3].ctypes.data, intercept))
        except BaseException:
            self.close()
            raise
        self._preprocess = self._cpu.preprocess_seq
        self._score = self._gpu.gpu_score
        self._score_args = (self._handle, self.transformed.ctypes.data,
                            self.probability.ctypes.data, c.byref(self._ms))

    def _check(self, code):
        if code:
            message = self._gpu.gpu_error(code).decode(errors="replace")
            raise RuntimeError(f"CUDA error {code}: {message}")

    def run(self):
        if not self._handle:
            raise RuntimeError("GPU batch is closed")
        self.preprocess_seconds = self._preprocess(*self._pre_args)
        self._check(self._score(*self._score_args))
        return self.probability

    @property
    def kernel_seconds(self):
        return self._ms.value / 1000.0

    def close(self):
        if self._handle:
            status = self._gpu.gpu_destroy(self._handle)
            self._handle.value = None
            self._check(status)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()
