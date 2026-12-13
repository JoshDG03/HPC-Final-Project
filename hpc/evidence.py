"""Audit the run against its plan, derive summaries from raw times, and package evidence."""
import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .benchmark import read_json, sha, write_csv, write_json


def summarize(raw):
    grouped = {}
    for row in raw:
        grouped.setdefault((row["host"], row["id"]), []).append(row)
    rows = []
    for (host, config_id), observations in grouped.items():
        first = observations[0]
        latency = np.array([float(r["latency_s"]) for r in observations])
        elapsed = sum(float(r["throughput_s"]) for r in observations)
        n = int(first["batch"])
        records = n * sum(int(r["repeats"]) for r in observations)
        row = dict(host=host, id=config_id, backend=first["backend"], batch=n, workers=int(first["workers"]),
                   schedule=first["schedule"], chunk=int(first["chunk"]), block=int(first["block"]),
                   samples=len(latency), median_ms=float(np.median(latency) * 1000),
                   p95_ms=float(np.percentile(latency, 95) * 1000), throughput_records=records,
                   throughput_seconds=elapsed, records_per_s=records / elapsed)
        for stage in ("preprocess", "score", "kernel"):
            if first.get(stage + "_s") not in (None, ""):
                row[stage + "_median_ms"] = float(np.median([float(r[stage + "_s"]) for r in observations]) * 1000)
        rows.append(row)
    baseline = {(r["host"], r["batch"]): r for r in rows if r["backend"] == "seq"}
    for r in rows:
        seq = baseline[r["host"], r["batch"]]
        r["speedup"] = seq["median_ms"] / r["median_ms"]
        if r["backend"] in ("mpi", "omp", "seq"):
            r["efficiency_pct"] = 100 * r["speedup"] / r["workers"]
        if r.get("kernel_median_ms", 0) > 0:
            r["score_to_kernel_ratio"] = seq["score_median_ms"] / r["kernel_median_ms"]
    return sorted(rows, key=lambda r: (r["host"], r["batch"], r["backend"], r["workers"],
                                       r["schedule"], r["chunk"], r["block"]))


def audit(root):
    plan = read_json(root / "plan.json")
    for name, digest in plan["sources"].items():
        if sha(name) != digest:
            raise ValueError(f"Measured implementation changed: {name}")
    for name, digest in plan["native_binaries"].items():
        if sha(Path("build") / name) != digest:
            raise ValueError(f"Measured binary changed: {name}")
    for name, digest in plan["datasets"].items():
        if sha(Path("artifacts") / name) != digest:
            raise ValueError(f"Measured input changed: {name}")
    test_bytes = (root / "tests.log").read_bytes()
    test_log = test_bytes.decode("utf-16" if test_bytes.startswith(b"\xff\xfe") else "utf-8-sig")
    if not re.search(r"\b\d+ passed\b", test_log) or re.search(r"\b(failed|error|skipped)\b", test_log, re.IGNORECASE):
        raise ValueError("Expected completed fixture test log")
    raw, validation, placement = [], [], {}
    ids = {c["id"] for c in plan["configurations"]}
    found = {p.parent.name for p in (root / "configs").glob("*/result.json")}
    if ids != found:
        raise ValueError(f"Missing or unexpected checkpoints: {sorted(ids ^ found)}")
    for c in plan["configurations"]:
        info = {k: c[k] for k in ("id", "backend", "batch", "workers", "schedule", "chunk", "block")}
        info["host"] = plan["host"]
        result = read_json(root / "configs" / c["id"] / "result.json")
        where = result["placement"]
        placement[c["id"]] = where
        workers = where.get("actual_ranks", where.get("actual_workers"))
        if workers != c["workers"]:
            raise ValueError(f"Unexpected worker count for {c['id']}")
        trials = result["trials"]
        if [r["trial"] for r in trials] != list(range(1, c["trials"] + 1)) or c["trials"] < 30 or c["warmups"] < 3:
            raise ValueError(f"Incomplete trial series in {c['id']}")
        for t in trials:
            if t["repeats"] != c["repeats"] or any(not np.isfinite(t[k]) or t[k] <= 0 for k in ("latency_s", "throughput_s")):
                raise ValueError(f"Invalid timing in {c['id']}")
            raw.append({**info, **t})
        comparisons = result["validation"]
        if {(v["scope"], v["comparator"]) for v in comparisons} != {
            (s, b) for s in ("full", "batch") for b in ("reference", "sequential")
        }:
            raise ValueError(f"Missing validation for {c['id']}")
        for v in comparisons:
            expected_rows = plan["rows"] if v["scope"] == "full" else c["batch"]
            if (v["rows"] != expected_rows or v["label_mismatches"] or v["outside_tolerance"]
                    or not 0 <= v["max_abs_diff"] <= plan["probability_tolerance"]):
                raise ValueError(f"Agreement failed for {c['id']}")
            if not 0 <= v["transformed_vs_reference_max_abs_diff"] <= plan["probability_tolerance"]:
                raise ValueError(f"Transformation agreement failed for {c['id']}")
            validation.append({**info, **v})
    pilot_files = list((root / "pilot").glob("*/result.json"))
    pilot_backends = {read_json(p.parent / "config.json")["backend"] for p in pilot_files
                      if len(read_json(p)["trials"]) >= 3}
    if pilot_backends != {c["backend"] for c in plan["configurations"]}:
        raise ValueError("Missing pilot")
    write_csv(root / "raw_trials.csv", raw)
    write_csv(root / "validation.csv", validation)
    write_json(root / "placement.json", placement)
    with (root / "raw_trials.csv").open(encoding="utf8", newline="") as stream:
        summary = summarize(csv.DictReader(stream))
    write_csv(root / "summary.csv", summary)
    quality = read_json(root / "quality.json")
    if sum(int(quality[k]) for k in quality if k.lower() in {"tp", "tn", "fp", "fn"}) != plan["rows"]:
        raise ValueError("Confusion counts do not cover the held-out set")
    write_csv(root / "quality.csv", [dict(host=plan["host"], unique_rows=plan["rows"], **quality)])
    from .plots import make_plots
    make_plots(root, summary, quality, plan["host"])
    return summary, validation


def verify_zip(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        manifest = json.loads(archive.read("SHA256.json"))
        if (len(set(names)) != len(names) or set(names) != set(manifest) | {"SHA256.json"}
                or any(Path(n).is_absolute() or ".." in Path(n).parts for n in names)):
            raise ValueError("Incorrect archive inventory")
        for name, digest in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f"Hash mismatch in {name}")
    return len(manifest)


def package(root):
    plan = read_json(root / "plan.json")
    paths = {}
    for folder, patterns in {"hpc": ("*.py",), "scripts": ("*.ps1", "*.py", "*.sh"), "tests": ("*.py",),
                             "native": ("*.cpp", "*.h", "*.cu", "*.cuh", "*.hpp")}.items():
        for pattern in patterns:
            for p in Path(folder).glob(pattern):
                paths[p.as_posix()] = p
    for name in ("README.md", ".gitignore", "requirements.txt", "REPORT_NOTES.md", "DATA_REFERENCES.md"):
        if Path(name).exists():
            paths[name] = Path(name)
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in (".csv", ".json", ".png", ".log", ".txt", ".md"):
            paths["evidence/" + root.name + "/" + p.relative_to(root).as_posix()] = p
    # The exporter explicitly allows model parameters and aggregate metadata only.
    for name in ("model.json", "metadata.json", "manifest.json"):
        p = Path("artifacts") / name
        if p.is_file():
            if sha(p) != plan["datasets"].get(name):
                raise ValueError(f"Prepared artifact changed since measurement: {name}")
            paths[p.as_posix()] = p
    target = Path("dist") / (root.name + "-evidence.zip")
    target.parent.mkdir(exist_ok=True)
    with ZipFile(target.with_suffix(".tmp"), "w", ZIP_DEFLATED) as archive:
        for name, p in sorted(paths.items()):
            archive.write(p, name)
        archive.writestr("SHA256.json", json.dumps({name: sha(p) for name, p in sorted(paths.items())}, indent=2))
    verify_zip(target.with_suffix(".tmp"))
    target.with_suffix(".tmp").replace(target)
    target.with_suffix(".sha256").write_text(sha(target) + "  " + target.name + "\n", encoding="ascii")
    print(f"{target} ({target.stat().st_size:,} bytes), SHA-256 {sha(target)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    p = parser.add_mutually_exclusive_group(required=True)
    p.add_argument("--run", type=Path)
    p.add_argument("--verify-zip", type=Path)
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()
    if args.verify_zip:
        print(f"Verified {verify_zip(args.verify_zip)} archived file hashes.")
        return
    summary, validation = audit(args.run)
    print(f"Audited {len(summary)} configurations and {len(validation)} agreement checks.")
    if args.package:
        from .report import write_report
        write_report(args.run, summary, validation)
        write_json(args.run / "completion.json", dict(status="complete", audited_at_utc=datetime.now(timezone.utc).isoformat(),
                   configurations=len(summary), agreement_checks=len(validation),
                   measured_trials=sum(row["samples"] for row in summary)))
        package(args.run)


if __name__ == "__main__":
    main()
