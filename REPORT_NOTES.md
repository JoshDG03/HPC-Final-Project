# Report notes

## 1. Problem, dataset and implementation

For a fixed binary classifier, this experiment asks how CPU threads, GPU inference and MPI distribution affect throughput and batch latency, and whether their predictions agree. The measurements use offline labeled flow records from the official UNSW-NB15 named training and testing CSVs downloaded from UNSW's public distribution.

The training split has 175,341 rows and the held-out split has 82,332 rows. Their label frequencies are {'0': 56000, '1': 119341} and {'0': 37000, '1': 45332}, respectively. The complete schema, source URLs, hashes and per-column missing counts are recorded in metadata.json. Numeric nonfinite values become missing. Training medians impute missing values, then training population means and standard deviations normalize each feature. Entirely missing training columns use median zero and constant columns use scale one.

The fixed feature list has 37 entries.

dur, spkts, dpkts, sbytes, dbytes, rate, sttl, dttl, sload, dload, sloss, dloss, sinpkt, dinpkt, sjit, djit, swin, dwin, tcprtt, synack, ackdat, smean, dmean, trans_depth, response_body_len, ct_srv_src, ct_state_ttl, ct_dst_ltm, ct_src_dport_ltm, ct_dst_sport_ltm, ct_dst_src_ltm, is_ftp_login, ct_ftp_cmd, ct_flw_http_mthd, ct_src_ltm, ct_srv_dst, is_sm_ips_ports.

Excluded fields and reasons follow.

| Field | Reason |
| --- | --- |
| id | Partition row identifier |
| attack_cat | Ground-truth attack family |
| label | Binary ground truth (attack = 1) |
| proto | Categorical protocol |
| service | Categorical application service |
| state | Categorical connection state |
| stcpb | Source TCP base sequence number; per-flow identifier-like value |
| dtcpb | Destination TCP base sequence number; per-flow identifier-like value |

The logistic regression uses float64, seed 5019, solver liblinear, L2 regularization, C=1.0, tolerance 1e-06 and maximum 1500 iterations. It converged in 17 iterations. The model was trained once using training data only. The probability threshold is >= 0.5. Portable JSON stores feature order, preprocessing parameters, coefficients, intercept, dtypes and training settings. A manifest verifies those files and the frozen ordered test arrays. The liblinear interface is deprecated in installed scikit-learn 1.10.0, so reproduction should use the recorded package versions.

Sequential C++ and OpenMP share scalar row functions and compiler flags. The OpenMP loops use schedule(runtime), read-only parameters, row-local accumulators and disjoint outputs. Dynamic resizing is disabled and actual team sizes are checked. CUDA C++ assigns one row to each global thread index, checks bounds, and scores the same standardized float64 records. A stable sigmoid handles large positive and negative logits. NVIDIA NVRTC compiles the device kernel to PTX for compute_120. The CUDA Runtime loads and executes that kernel on the local GPU. Device buffers and events are allocated before timings and weights remain resident until context cleanup. Every request includes sequential CPU preprocessing and the input/output transfers.

MPI broadcasts the frozen model and uses Scatterv and Gatherv on contiguous float64 buffers. Input counts and displacements are in feature elements, and output counts and displacements are in rows. Uneven and zero-row partitions are supported. Every rank invokes the same single-thread compiled pipeline. Error handling coordinates root failures and aborts the communicator for failures between collectives.

The supplied Rivera Lectures 5–6 informed loop work sharing, scheduling and omp_get_wtime. Lecture 7 informed MPI collectives and timing. Lecture 9 informed CUDA indexing, memory operations and event timing. Eijkhout's supplied book informed mpi4py buffer collectives and maximum rank wall-time aggregation. Dataset attribution and the five publications requested by UNSW are in DATA_REFERENCES.md. [UNSW dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset), [Eijkhout's book](https://theartofhpc.com/pcse/)

## 2. Validation and experimental methodology

The host alias is windows-local. It runs Windows-11-10.0.26300-SP0 on Intel(R) Core(TM) i7-14650HX, with 16 physical cores, 24 logical cores and 15.61 GiB RAM. The GPU inventory is NVIDIA GeForce RTX 5060 Laptop GPU, 592.00, 8151 MiB, 12.0. Compiler flags and CUDA 13.1/NVRTC details are recorded in toolchain.json. MPI library versions and per-rank allowed logical CPUs are in placement.json. MPI used a single Windows host with operating-system placement. The CPU contains performance and efficiency cores, which limits comparisons based only on worker count. OMP_WAIT_POLICY=PASSIVE and all relevant BLAS/native thread limits are recorded in environment.json.

Thirteen fixture tests passed before measurement. They exercise known outputs, threshold ties, extreme logits, constant and missing features, training-only parameter independence, invalid labels, missing columns, feature exclusion/order, odd batches, partial CUDA blocks and fewer rows than MPI ranks. Synthetic fixtures supply verification only. A separate NumPy/SciPy implementation verifies transformed features, probabilities and labels. Full held-out predictions and every batch configuration were checked outside timings. The predeclared float64 absolute probability tolerance is 1e-9. Across 236 comparisons the largest absolute probability difference was 1.255e-14, with 0 probabilities outside tolerance and 0 label mismatches.

The 59 configurations cover batches 1, 256, 4096 and 82332, OpenMP threads and MPI ranks 1, 2, 4, 8 and 16, and CUDA blocks 128, 256 and 512. Static scheduling with default chunks is the main scaling series. Additional full-size schedule trials use 16 threads and chunk 64 for static, dynamic and guided. CUDA block 256 is primary. PCG64 seed 5019 fixes test-row order and seed 5019 randomizes configuration order. Separate pilot results are excluded. Each configuration has three excluded warmups and 100 measured single-request latency observations, totaling 5,900 observations.

Each request starts with raw numeric input already in memory and ends with ordered host probabilities and thresholded labels. CPU timing includes dispatch, imputation, standardization and scoring. CUDA timing includes CPU preprocessing, host-to-device input, scoring, device-to-host output, synchronization and host thresholding. Its event diagnostic covers only the kernel. MPI timing includes Scatterv, rank-local computation, Gatherv and root thresholding. A barrier precedes each MPI observation, then MPI.Wtime intervals are reduced with MPI.MAX. Initialization, allocation, training, process launch, disk I/O and correctness work occur outside steady-state times.

Batch 1 throughput trials repeat 32 requests and batch 256 trials repeat eight requests. Their single-request latencies remain separate observations. At larger sizes the single-request observation also supplies throughput. Throughput equals total processed records divided by total measured seconds. Median and p95 use single-request samples, with NumPy's linear percentile interpolation. Speedup is same-host sequential median divided by the corresponding parallel median, at the same batch size. CPU efficiency is speedup divided by worker count. Stage diagnostics are measured separately from total wall time and include instrumentation overhead. Kernel time is compared only with CPU scoring time.

Reproduce with the exact PowerShell commands in README.md. The measured run is evidence/20261212T183000Z. Resume completed checkpoints with the same --run destination and --trials 100. Run python -m hpc.evidence --run evidence/20261212T183000Z --package to regenerate summary.csv from raw_trials.csv, audit completeness, produce figures and create the ZIP. The archive has an entry hash manifest and a SHA-256 sidecar. Raw data is reconstructed from the official testing CSV with python -m hpc.data reconstruct --csv data/raw/UNSW_NB15_testing-set.csv. All GPU measurements ran locally, so the conditional Colab fallback was unnecessary.

## 3. Measured results, interpretation and limitations

Quality uses 82,332 unique held-out rows once. Repeated timing requests increase throughput record counts while leaving the quality population fixed. All backends produced identical decisions.

| TP | TN | FP | FN | Accuracy | Precision | Recall | F1 | False-positive rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42705 | 21076 | 15924 | 2627 | 0.77468 | 0.72839 | 0.94205 | 0.82156 | 0.43038 |

Recall was 94.20%, accuracy was 77.47%, and the false-positive rate was 43.04%. The high false-positive rate limits this fixed numeric-feature classifier's usefulness for operational alerts. The experiment measures implementation performance for this model. The test split was used only for final evaluation and benchmarking.

Full-batch measurements follow. Every row has 100 single-request samples. CUDA uses block 256.

| Backend | Workers | Median ms | p95 ms | Records/s | Speedup | CPU efficiency % |
| --- | --- | --- | --- | --- | --- | --- |
| cuda | 1 | 5.2969 | 10.782 | 1.3276e+07 | 0.86892 |  |
| mpi | 1 | 6.6554 | 7.2473 | 1.2322e+07 | 0.69155 | 69.155 |
| mpi | 2 | 4.9372 | 5.4393 | 1.6625e+07 | 0.93222 | 46.611 |
| mpi | 4 | 4.3108 | 4.7083 | 1.8921e+07 | 1.0677 | 26.692 |
| mpi | 8 | 4.159 | 5.3139 | 1.898e+07 | 1.1067 | 13.833 |
| mpi | 16 | 5.2943 | 6.0825 | 1.5346e+07 | 0.86933 | 5.4333 |
| omp | 1 | 4.6441 | 5.3669 | 1.7336e+07 | 0.99106 | 99.106 |
| omp | 2 | 2.904 | 3.4585 | 2.8585e+07 | 1.5849 | 79.246 |
| omp | 4 | 1.6627 | 1.8638 | 4.9579e+07 | 2.7682 | 69.205 |
| omp | 8 | 1.1057 | 1.5465 | 7.0414e+07 | 4.1626 | 52.032 |
| omp | 16 | 1.2935 | 1.5118 | 6.2827e+07 | 3.5581 | 22.238 |
| seq | 1 | 4.6026 | 5.092 | 1.7915e+07 | 1 | 100 |

At full size the lowest OpenMP median was 1.106 ms at 8 threads, giving 4.16x speedup. The lowest MPI median was 4.159 ms at 8 ranks, giving 1.11x speedup. CUDA block 256 had a total median of 5.297 ms and 0.869x speedup. These comparisons all use the matched sequential median of 4.603 ms on the same host.

Single-record measurements follow, including all primary scaling worker counts.

| Backend | Workers | Median ms | p95 ms | Records/s | Speedup | CPU efficiency % |
| --- | --- | --- | --- | --- | --- | --- |
| cuda | 1 | 0.0691 | 0.10344 | 14092 | 0.034732 |  |
| mpi | 1 | 0.0043 | 0.0045 | 2.591e+05 | 0.55814 | 55.814 |
| mpi | 2 | 0.0045 | 0.00872 | 2.4783e+05 | 0.53333 | 26.667 |
| mpi | 4 | 0.0046 | 0.0139 | 2.3845e+05 | 0.52174 | 13.043 |
| mpi | 8 | 0.0065 | 0.018125 | 1.7134e+05 | 0.36923 | 4.6154 |
| mpi | 16 | 0.0107 | 0.02083 | 1.1316e+05 | 0.2243 | 1.4019 |
| omp | 1 | 0.0145 | 0.018755 | 62186 | 0.16552 | 16.552 |
| omp | 2 | 0.0425 | 0.052435 | 23430 | 0.056471 | 2.8235 |
| omp | 4 | 0.05535 | 0.0664 | 17710 | 0.04336 | 1.084 |
| omp | 8 | 0.0815 | 0.11017 | 12052 | 0.029448 | 0.3681 |
| omp | 16 | 0.1243 | 0.13366 | 7913.6 | 0.019308 | 0.12068 |
| seq | 1 | 0.0024 | 0.0026 | 4.1729e+05 | 1 | 100 |

The observed small-batch overhead and scaling limits are visible in these measurements. OpenMP enters and joins two parallel loops per request. MPI transfers and gathers batches even when few rows are available. CUDA always includes sequential preprocessing and host/device transfers. This workload has only 37 features per row, so dispatch and communication can occupy a substantial fraction of small requests. Hardware counters, clock rates, thermals and competing application loads were unmeasured, so causal attribution remains limited. Configurations were randomized once, and observations were collected in groups by configuration.

Full-size schedule sensitivity uses equal worker counts and chunk 64.

| Schedule | Chunk | Threads | Median ms | p95 ms | Records/s |
| --- | --- | --- | --- | --- | --- |
| dynamic | 64 | 16 | 1.1901 | 1.4033 | 6.7789e+07 |
| guided | 64 | 16 | 0.86345 | 1.2186 | 8.9036e+07 |
| static | 64 | 16 | 1.3666 | 1.6228 | 6.1379e+07 |

Full-size CUDA block sensitivity and stage diagnostics follow. The CPU scoring median is 1.9999 ms. The scoring/kernel ratio uses CPU scoring alone. Total pipeline speedup uses matched host wall time.

| Block threads | Total median ms | Total p95 ms | CPU preprocessing ms | CUDA kernel ms | CPU scoring / kernel | Pipeline speedup |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 5.5034 | 5.9518 | 3 | 0.2003 | 9.9841 | 0.83631 |
| 256 | 5.2969 | 10.782 | 3 | 0.16075 | 12.441 | 0.86892 |
| 512 | 5.3007 | 5.7288 | 3 | 0.14848 | 13.469 | 0.8683 |

The recorded omp_get_wtime stage diagnostics are quantized at approximately one millisecond on this Windows runtime, including zero-valued diagnostics for many short stages. CPU scoring/kernel ratios therefore have limited precision. Total CPU and CUDA request latencies use perf_counter_ns, and MPI uses MPI.Wtime. The coarse stage diagnostics do not supply the total pipeline latency or throughput calculations.

Throughput and latency use different aggregations and, at small batch sizes, separate observations. p95 describes the recorded sample distribution, with 100 observations per configuration. A single-host MPI experiment establishes correctness and local distribution costs. Multi-host scaling requires further measurements. The frozen model, numeric feature selection and public benchmark distribution also limit generalization to contemporary live traffic.

![Throughput and batch latency](evidence/20261212T183000Z/figures/throughput_latency.png)

*Throughput, median latency and p95 latency by batch size on the Windows host. The legend fixes worker counts and CUDA block size.*

![CPU speedup and efficiency](evidence/20261212T183000Z/figures/cpu_scaling.png)

*CPU speedup and worker efficiency use the same-host sequential median at each batch size. Distinct markers identify batch sizes.*

![Held-out confusion matrix](evidence/20261212T183000Z/figures/confusion.png)

*Confusion counts cover the 82,332 unique held-out records. Percentages are normalized within each true class.*

The source, commands, raw trials, summaries, validation, quality, placement, metadata and figures are packaged in dist/20261212T183000Z-evidence.zip. Completed checkpoint results remain reusable. Manual intervention is unnecessary for this completed local run.
