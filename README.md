# High-performance network intrusion detection

This project measures one frozen logistic regression model across compiled sequential C++, OpenMP, CUDA C++ and mpi4py. Inputs are offline UNSW-NB15 official labeled flow CSVs. The complete measured results and limitations are in [REPORT_NOTES.md](REPORT_NOTES.md).

## Windows reproduction

Use native PowerShell from the repository root. Install 64-bit Python 3.14, MSYS2 UCRT64 GCC and Microsoft MPI Runtime 10.1. The GPU build requires NVIDIA drivers and CUDA 12.6+ headers, runtime DLLs and NVRTC. The build script discovers standard CUDA installations and the toolkit bundled with MATLAB. It compiles actual CUDA C++ to PTX with NVRTC, then loads the kernel using the CUDA Runtime. On this machine the toolkit is CUDA 13.1 and the GPU is an RTX 5060 Laptop.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/download.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -Cuda
.\.venv\Scripts\python.exe -m hpc.data prepare
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run.ps1 -Trials 100
```

The run script prints its evidence destination. It runs all fixture tests, excluded pilots and the complete randomized matrix before auditing summaries and packaging the source and evidence. For package versions from the measured run, install its requirements-lock.txt. The scikit-learn liblinear interface used here is deprecated in 1.10, and works in the recorded environment. Use the recorded package versions for reproduction.

If the university download changes, visit the official dataset page, open its shared folder, then CSV Files / Training and Testing Sets. Place UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv in data/raw. Preparation checks their recorded SHA-256 hashes before fitting. Dataset access and required citations are documented in [DATA_REFERENCES.md](DATA_REFERENCES.md).

To resume an interrupted measurement, supply the same destination and trial count. Completed configuration checkpoints are retained and their model, data, source, binary and environment identities are checked.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run.ps1 -Run evidence/20261212T183000Z -Trials 100
.\.venv\Scripts\python.exe -m hpc.evidence --run evidence/20261212T183000Z --package
.\.venv\Scripts\python.exe -m hpc.evidence --verify-zip dist/20261212T183000Z-evidence.zip
```

Archive consumers can recover the identical ordered test arrays using the official testing CSV and the bundled frozen model and manifest.

```powershell
.\.venv\Scripts\python.exe -m hpc.data reconstruct --csv data/raw/UNSW_NB15_testing-set.csv
```

## Code and timing

The ctypes interface is implemented in hpc/native.py. Cpu(raw, median, mean, scale, weights, intercept, threads=0) selects sequential execution. Positive threads select OpenMP with an explicit runtime schedule and chunk. Gpu accepts block=128, 256 or 512. Inputs and parameters are contiguous float64 arrays. run() reuses the same output buffer, so copy returned probabilities when retaining earlier requests. GPU contexts require close() or a with block. Native C ABI definitions are in native/cpu.cpp and native/gpu.cpp.

Each timed request begins with in-memory raw numeric rows and ends with ordered host probabilities and thresholded labels. CPU times include ctypes dispatch, imputation, standardization and scoring. CUDA includes sequential CPU preprocessing, input transfer, event-timed scoring, output transfer, synchronization and host thresholding. Buffers and CUDA weights are resident across requests. MPI includes Scatterv, compiled sequential work per rank, Gatherv and root thresholding. A barrier precedes each MPI observation and the maximum rank interval is retained. Setup, training, process launch, file access and correctness comparisons occur outside inference timings.

Batch sizes are 1, 256, 4096 and 82332. OpenMP threads and MPI ranks are 1, 2, 4, 8 and 16, bounded by physical cores. Static scheduling with default chunks supplies main scaling. Static, dynamic and guided schedules additionally use chunk 64 with 16 threads on the full split. CUDA blocks are 128, 256 and 512, with 256 primary. There are three excluded warmups and 100 single-request latency observations per configuration. Separate throughput observations repeat requests 32 times at batch 1 and eight times at batch 256. Larger batches use the latency observation for throughput. Throughput divides total processed records by total elapsed time. Speedup compares medians against sequential execution at the same batch size on the same host.

The independent NumPy/SciPy reference uses the same frozen training-only parameters. Absolute probability tolerance is 1e-9 and label agreement is exact at probability >= 0.5. Validation covers full test predictions and each configuration's batch outside timings. Synthetic fixtures are restricted to verification.

## Evidence

The timestamped directory contains the frozen run plan, environment, build metadata, package versions, commands, test and benchmark logs, individual trial CSV, derived summary CSV, per-configuration validation, quality tables, rank placement, figures and results notes. dist contains a ZIP and its SHA-256 sidecar. Every archived file has a SHA-256 entry. Source and frozen parameters are bundled alongside evidence. Raw CSVs, test arrays, virtual environments and build products remain local.

All GPU experiments ran locally. The conditional Colab workflow in the brief was unnecessary. MPI ranks ran on one Windows host with operating-system placement and one native thread per rank. The recorded CPU is heterogeneous, so its 16 physical cores have differing capabilities.
