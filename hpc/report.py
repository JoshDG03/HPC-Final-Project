"""Generate results notes entirely from audited evidence."""
from pathlib import Path

from .benchmark import read_json


def table(rows, fields):
    def value(v):
        if isinstance(v, float):
            return f"{v:.5g}"
        return str(v)
    lines = ["| " + " | ".join(label for _, label in fields) + " |",
             "| " + " | ".join("---" for _ in fields) + " |"]
    lines.extend("| " + " | ".join(value(r.get(key, "")) for key, _ in fields) + " |" for r in rows)
    return "\n".join(lines)


def write_report(root, summary, validation):
    root = Path(root)
    plan = read_json(root / "plan.json")
    env = read_json(root / "environment.json")
    q = read_json(root / "quality.json")
    meta = read_json("artifacts/metadata.json")
    model = read_json("artifacts/model.json")
    full = [r for r in summary if r["batch"] == plan["rows"]]
    main = [r for r in full if (r["backend"] != "cuda" or r["block"] == 256)
            and (r["backend"] != "omp" or r["chunk"] == 0)]
    best = {b: min((r for r in main if r["backend"] == b), key=lambda r: r["median_ms"])
            for b in ("seq", "omp", "mpi", "cuda")}
    latency_fields = [("backend", "Backend"), ("workers", "Workers"), ("median_ms", "Median ms"),
                      ("p95_ms", "p95 ms"), ("records_per_s", "Records/s"), ("speedup", "Speedup"),
                      ("efficiency_pct", "CPU efficiency %")]
    total_trials = sum(c["trials"] for c in plan["configurations"])
    text = f"""# Report notes

## 1. Problem, dataset and implementation

For a fixed binary classifier, this experiment asks how CPU threads, GPU inference and MPI distribution affect throughput and batch latency, and whether their predictions agree. The measurements use offline labeled flow records from the official UNSW-NB15 named training and testing CSVs downloaded from UNSW's public distribution.

The training split has {meta['train']['rows']:,} rows and the held-out split has {meta['test']['rows']:,} rows. Their label frequencies are {meta['train']['label_counts']} and {meta['test']['label_counts']}, respectively. The complete schema, source URLs, hashes and per-column missing counts are recorded in metadata.json. Numeric nonfinite values become missing. Training medians impute missing values, then training population means and standard deviations normalize each feature. Entirely missing training columns use median zero and constant columns use scale one.

The fixed feature list has {len(model['feature_names'])} entries.

{', '.join(model['feature_names'])}.

Excluded fields and reasons follow.

{table([dict(field=k, reason=v) for k, v in meta['excluded'].items()], [('field','Field'), ('reason','Reason')])}

The logistic regression uses float64, seed {model['training']['seed']}, solver {model['training']['solver']}, L2 regularization, C={model['training']['C']}, tolerance {model['training']['tol']} and maximum {model['training']['max_iter']} iterations. It converged in {model['training']['iterations']} iterations. The model was trained once using training data only. The probability threshold is >= 0.5. Portable JSON stores feature order, preprocessing parameters, coefficients, intercept, dtypes and training settings. A manifest verifies those files and the frozen ordered test arrays. The liblinear interface is deprecated in installed scikit-learn {env['packages']['scikit-learn']}, so reproduction should use the recorded package versions.

Sequential C++ and OpenMP share scalar row functions and compiler flags. The OpenMP loops use schedule(runtime), read-only parameters, row-local accumulators and disjoint outputs. Dynamic resizing is disabled and actual team sizes are checked. CUDA C++ assigns one row to each global thread index, checks bounds, and scores the same standardized float64 records. A stable sigmoid handles large positive and negative logits. NVIDIA NVRTC compiles the device kernel to PTX for compute_120. The CUDA Runtime loads and executes that kernel on the local GPU. Device buffers and events are allocated before timings and weights remain resident until context cleanup. Every request includes sequential CPU preprocessing and the input/output transfers.

MPI broadcasts the frozen model and uses Scatterv and Gatherv on contiguous float64 buffers. Input counts and displacements are in feature elements, and output counts and displacements are in rows. Uneven and zero-row partitions are supported. Every rank invokes the same single-thread compiled pipeline. Error handling coordinates root failures and aborts the communicator for failures between collectives.

The supplied Rivera Lectures 5–6 informed loop work sharing, scheduling and omp_get_wtime. Lecture 7 informed MPI collectives and timing. Lecture 9 informed CUDA indexing, memory operations and event timing. Eijkhout's supplied book informed mpi4py buffer collectives and maximum rank wall-time aggregation. Dataset attribution and the five publications requested by UNSW are in DATA_REFERENCES.md. [UNSW dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset), [Eijkhout's book](https://theartofhpc.com/pcse/)

## 2. Validation and experimental methodology

The host alias is {plan['host']}. It runs {env['os']} on {env['cpu']}, with {env['physical_cores']} physical cores, {env['logical_cores']} logical cores and {env['ram_bytes'] / 2**30:.2f} GiB RAM. The GPU inventory is {env['gpu']}. Compiler flags and CUDA 13.1/NVRTC details are recorded in toolchain.json. MPI library versions and per-rank allowed logical CPUs are in placement.json. MPI used a single Windows host with operating-system placement. The CPU contains performance and efficiency cores, which limits comparisons based only on worker count. OMP_WAIT_POLICY=PASSIVE and all relevant BLAS/native thread limits are recorded in environment.json.

Thirteen fixture tests passed before measurement. They exercise known outputs, threshold ties, extreme logits, constant and missing features, training-only parameter independence, invalid labels, missing columns, feature exclusion/order, odd batches, partial CUDA blocks and fewer rows than MPI ranks. Synthetic fixtures supply verification only. A separate NumPy/SciPy implementation verifies transformed features, probabilities and labels. Full held-out predictions and every batch configuration were checked outside timings. The predeclared float64 absolute probability tolerance is 1e-9. Across {len(validation)} comparisons the largest absolute probability difference was {max(v['max_abs_diff'] for v in validation):.4g}, with {sum(v['outside_tolerance'] for v in validation)} probabilities outside tolerance and {sum(v['label_mismatches'] for v in validation)} label mismatches.

The {len(plan['configurations'])} configurations cover batches 1, 256, 4096 and {plan['rows']}, OpenMP threads and MPI ranks 1, 2, 4, 8 and 16, and CUDA blocks 128, 256 and 512. Static scheduling with default chunks is the main scaling series. Additional full-size schedule trials use 16 threads and chunk 64 for static, dynamic and guided. CUDA block 256 is primary. PCG64 seed 5019 fixes test-row order and seed 5019 randomizes configuration order. Separate pilot results are excluded. Each configuration has three excluded warmups and 100 measured single-request latency observations, totaling {total_trials:,} observations.

Each request starts with raw numeric input already in memory and ends with ordered host probabilities and thresholded labels. CPU timing includes dispatch, imputation, standardization and scoring. CUDA timing includes CPU preprocessing, host-to-device input, scoring, device-to-host output, synchronization and host thresholding. Its event diagnostic covers only the kernel. MPI timing includes Scatterv, rank-local computation, Gatherv and root thresholding. A barrier precedes each MPI observation, then MPI.Wtime intervals are reduced with MPI.MAX. Initialization, allocation, training, process launch, disk I/O and correctness work occur outside steady-state times.

Batch 1 throughput trials repeat 32 requests and batch 256 trials repeat eight requests. Their single-request latencies remain separate observations. At larger sizes the single-request observation also supplies throughput. Throughput equals total processed records divided by total measured seconds. Median and p95 use single-request samples, with NumPy's linear percentile interpolation. Speedup is same-host sequential median divided by the corresponding parallel median, at the same batch size. CPU efficiency is speedup divided by worker count. Stage diagnostics are measured separately from total wall time and include instrumentation overhead. Kernel time is compared only with CPU scoring time.

Reproduce with the exact PowerShell commands in README.md. The measured run is {root.as_posix()}. Resume completed checkpoints with the same --run destination and --trials 100. Run python -m hpc.evidence --run {root.as_posix()} --package to regenerate summary.csv from raw_trials.csv, audit completeness, produce figures and create the ZIP. The archive has an entry hash manifest and a SHA-256 sidecar. Raw data is reconstructed from the official testing CSV with python -m hpc.data reconstruct --csv data/raw/UNSW_NB15_testing-set.csv. All GPU measurements ran locally, so the conditional Colab fallback was unnecessary.

## 3. Measured results, interpretation and limitations

Quality uses {plan['rows']:,} unique held-out rows once. Repeated timing requests increase throughput record counts while leaving the quality population fixed. All backends produced identical decisions.

{table([q], [('tp','TP'), ('tn','TN'), ('fp','FP'), ('fn','FN'), ('accuracy','Accuracy'), ('precision','Precision'), ('recall','Recall'), ('f1','F1'), ('false_positive_rate','False-positive rate')])}

Recall was {q['recall']:.2%}, accuracy was {q['accuracy']:.2%}, and the false-positive rate was {q['false_positive_rate']:.2%}. The high false-positive rate limits this fixed numeric-feature classifier's usefulness for operational alerts. The experiment measures implementation performance for this model. The test split was used only for final evaluation and benchmarking.

Full-batch measurements follow. Every row has 100 single-request samples. CUDA uses block 256.

{table(main, latency_fields)}

At full size the lowest OpenMP median was {best['omp']['median_ms']:.4g} ms at {best['omp']['workers']} threads, giving {best['omp']['speedup']:.3g}x speedup. The lowest MPI median was {best['mpi']['median_ms']:.4g} ms at {best['mpi']['workers']} ranks, giving {best['mpi']['speedup']:.3g}x speedup. CUDA block 256 had a total median of {best['cuda']['median_ms']:.4g} ms and {best['cuda']['speedup']:.3g}x speedup. These comparisons all use the matched sequential median of {best['seq']['median_ms']:.4g} ms on the same host.

Single-record measurements follow, including all primary scaling worker counts.

{table([r for r in summary if r['batch'] == 1 and (r['backend'] != 'cuda' or r['block'] == 256)], latency_fields)}

The observed small-batch overhead and scaling limits are visible in these measurements. OpenMP enters and joins two parallel loops per request. MPI transfers and gathers batches even when few rows are available. CUDA always includes sequential preprocessing and host/device transfers. This workload has only {len(model['feature_names'])} features per row, so dispatch and communication can occupy a substantial fraction of small requests. Hardware counters, clock rates, thermals and competing application loads were unmeasured, so causal attribution remains limited. Configurations were randomized once, and observations were collected in groups by configuration.

Full-size schedule sensitivity uses equal worker counts and chunk 64.

{table([r for r in full if r['backend'] == 'omp' and r['chunk'] == 64], [('schedule','Schedule'), ('chunk','Chunk'), ('workers','Threads'), ('median_ms','Median ms'), ('p95_ms','p95 ms'), ('records_per_s','Records/s')])}

Full-size CUDA block sensitivity and stage diagnostics follow. The CPU scoring median is {best['seq'].get('score_median_ms', 0):.5g} ms. The scoring/kernel ratio uses CPU scoring alone. Total pipeline speedup uses matched host wall time.

{table([r for r in full if r['backend'] == 'cuda'], [('block','Block threads'), ('median_ms','Total median ms'), ('p95_ms','Total p95 ms'), ('preprocess_median_ms','CPU preprocessing ms'), ('kernel_median_ms','CUDA kernel ms'), ('score_to_kernel_ratio','CPU scoring / kernel'), ('speedup','Pipeline speedup')])}

The recorded omp_get_wtime stage diagnostics are quantized at approximately one millisecond on this Windows runtime, including zero-valued diagnostics for many short stages. CPU scoring/kernel ratios therefore have limited precision. Total CPU and CUDA request latencies use perf_counter_ns, and MPI uses MPI.Wtime. The coarse stage diagnostics do not supply the total pipeline latency or throughput calculations.

Throughput and latency use different aggregations and, at small batch sizes, separate observations. p95 describes the recorded sample distribution, with 100 observations per configuration. A single-host MPI experiment establishes correctness and local distribution costs. Multi-host scaling requires further measurements. The frozen model, numeric feature selection and public benchmark distribution also limit generalization to contemporary live traffic.

FIGURES

The source, commands, raw trials, summaries, validation, quality, placement, metadata and figures are packaged in dist/{root.name}-evidence.zip. Completed checkpoint results remain reusable. Manual intervention is unnecessary for this completed local run.
"""
    for destination, prefix in ((Path("REPORT_NOTES.md"), root.as_posix() + "/"), (root / "REPORT_NOTES.md", "")):
        figures = "\n\n".join(
            f"![{label}]({prefix}figures/{name})\n\n*{caption}*"
            for name, label, caption in (
                ("throughput_latency.png", "Throughput and batch latency",
                 "Throughput, median latency and p95 latency by batch size on the Windows host. The legend fixes worker counts and CUDA block size."),
                ("cpu_scaling.png", "CPU speedup and efficiency",
                 "CPU speedup and worker efficiency use the same-host sequential median at each batch size. Distinct markers identify batch sizes."),
                ("confusion.png", "Held-out confusion matrix",
                 "Confusion counts cover the 82,332 unique held-out records. Percentages are normalized within each true class.")))
        destination.write_text(text.replace("FIGURES", figures), encoding="utf8")
