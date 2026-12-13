"""Read the official named UNSW-NB15 splits, fit once and freeze portable arrays."""

import argparse
from array import array
import csv
import hashlib
from itertools import repeat
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
import warnings

import numpy as np

from . import reference


FEATURES = (
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl",
    "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit",
    "swin", "dwin", "tcprtt", "synack", "ackdat", "smean", "dmean",
    "trans_depth", "response_body_len", "ct_srv_src", "ct_state_ttl",
    "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm",
    "ct_srv_dst", "is_sm_ips_ports",
)
EXCLUDED = {
    "id": "Partition row identifier", "attack_cat": "Ground-truth attack family",
    "label": "Binary ground truth (attack = 1)",
    "proto": "Categorical protocol", "service": "Categorical application service",
    "state": "Categorical connection state",
    "stcpb": "Source TCP base sequence number; per-flow identifier-like value",
    "dtcpb": "Destination TCP base sequence number; per-flow identifier-like value",
}
TRAIN = "UNSW_NB15_training-set.csv"
TEST = "UNSW_NB15_testing-set.csv"
SOURCE = "https://research.unsw.edu.au/projects/unsw-nb15-dataset"
SHARE = ("https://unsw-my.sharepoint.com/:f:/g/personal/z5025758_ad_unsw_edu_au/"
         "EnuQZZn3XuNBjgfcUu4DIVMBLCHyoLHqOswirpOQifr1ag?e=gKWkLS")
SOURCE_FOLDER = ("/personal/z5025758_ad_unsw_edu_au/Documents/UNSW-NB15 dataset/"
                 "CSV Files/Training and Testing Sets")
OFFICIAL_HASHES = {
    TRAIN: "bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa",
    TEST: "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559",
}
SEED = 5019
FROZEN_FILES = ("model.json", "metadata.json", "test_X.npy", "test_y.npy")
MODEL_ARRAYS = ("median", "mean", "scale", "weights")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    # Fixed line endings are important for hash comparisons across hosts.
    Path(path).write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def source_url(name):
    return "https://unsw-my.sharepoint.com" + quote(f"{SOURCE_FOLDER}/{name}")


def read_split(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        missing = (set(FEATURES) | set(EXCLUDED)) - set(header)
        if missing or len(set(header)) != len(header):
            raise ValueError(f"{path.name}: duplicate or missing columns: {sorted(missing)}")
        feature_idx = [header.index(k) for k in FEATURES]
        label_idx = header.index("label")
        other_idx = [i for i, name in enumerate(header) if name not in FEATURES]
        feature_values = array("d")
        labels = bytearray()
        missing_counts = dict(zip(header, repeat(0)))
        for line, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(f"{path.name}, line {line}: wrong field count")
            if row[label_idx].strip() not in ("0", "1"):
                raise ValueError(f"{path.name}, line {line}: label must be 0 or 1")
            labels.append(int(row[label_idx]))
            try:
                feature_values.extend(float(row[i]) if row[i].strip() else np.nan for i in feature_idx)
            except ValueError as error:
                raise ValueError(f"{path.name}, line {line}: invalid numeric feature") from error
            for i in other_idx:
                if row[i].strip().lower() in ("", "-", "nan", "null"):
                    missing_counts[header[i]] += 1
    if not labels:
        raise ValueError(f"{path.name}: empty split")
    x = np.frombuffer(feature_values, dtype=np.float64).reshape(len(labels), len(FEATURES))
    y = np.frombuffer(labels, dtype=np.uint8)
    finite = np.isfinite(x)
    for name, count in zip(FEATURES, (~finite).sum(axis=0)):
        missing_counts[name] = int(count)
    x[~finite] = np.nan
    audit = {
        "filename": path.name, "rows": len(y), "sha256": sha256(path),
        "raw_bytes": path.stat().st_size, "columns_in_file_order": header,
        "label_counts": {str(i): int((y == i).sum()) for i in (0, 1)},
        "missing_by_column": missing_counts,
    }
    return x, y, audit


def fit_preprocessing(x):
    x = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(x)
    # Training columns without observations receive zero as the imputation value.
    median = np.zeros(x.shape[1], dtype=np.float64)
    for col in range(x.shape[1]):
        values = x[finite[:, col], col]
        if len(values):
            median[col] = np.median(values)
    imputed = np.where(finite, x, median)
    mean = imputed.mean(axis=0)
    scale = imputed.std(axis=0, ddof=0)
    # Direct equality also catches constant decimal values whose computed std
    # differs slightly from zero because of floating-point summation.
    constant = imputed.max(axis=0) == imputed.min(axis=0)
    mean[constant] = imputed[0, constant]
    scale[constant] = 1.0
    return {"median": median, "mean": mean, "scale": scale,
            "constant_training": constant.tolist(),
            "entirely_missing_training": (~finite.any(axis=0)).tolist()}


def fit_model(train_x, train_y):
    import sklearn
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    params = fit_preprocessing(train_x)
    fit_x = reference.transform(train_x, params)
    classifier = LogisticRegression(solver="liblinear", C=1.0, dual=False, random_state=SEED,
                                    tol=1e-6, max_iter=1500, intercept_scaling=1.0)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        classifier.fit(fit_x, train_y)
        iterations = int(classifier.n_iter_[0])
        if iterations >= classifier.max_iter or classifier.classes_.tolist() != [0, 1]:
            raise RuntimeError("Classifier did not converge with binary class order [0, 1]")
        params.update(weights=classifier.coef_[0].copy(), intercept=float(classifier.intercept_[0]))
        check = reference.agreement(classifier.predict_proba(fit_x)[:, 1],
                                    reference.probabilities(train_x, params))
        if check["outside_tolerance"] or check["label_mismatches"]:
            raise RuntimeError(f"Training probability export mismatch: {check}")
    params.update(feature_names=list(FEATURES), threshold=reference.THRESHOLD, dtype="float64",
                  format_version=1, training={"seed": SEED, "sklearn": sklearn.__version__,
                  "solver": "liblinear", "regularization": "L2", "C": 1.0, "dual": False,
                  "intercept_scaling": 1.0, "tol": classifier.tol, "max_iter": classifier.max_iter,
                  "iterations": iterations, "classes": [0, 1], "reference_export_check": check})
    return params


def ordered_test(x, y):
    order = np.random.Generator(np.random.PCG64(SEED)).permutation(len(y))
    return x[order], y[order]


def require_official(path, expected_name):
    if sha256(path) != OFFICIAL_HASHES[expected_name]:
        raise ValueError(f"Official {expected_name} SHA-256 mismatch. Inspect the source or download again.")


def prepare(raw="data/raw", directory="artifacts"):
    raw, directory = Path(raw), Path(directory)
    require_official(raw / TRAIN, TRAIN)
    require_official(raw / TEST, TEST)
    x_train, y_train, train = read_split(raw / TRAIN)
    model = fit_model(x_train, y_train)
    del x_train, y_train
    x, y, test = read_split(raw / TEST)
    x, y = ordered_test(x, y)
    for split in (train, test):
        split["source_url"] = source_url(split["filename"])
    audit = {"dataset": "UNSW-NB15 official named training/testing CSVs", "source": SOURCE,
             "distribution": SHARE, "train": train, "test": test, "feature_names": list(FEATURES),
             "excluded": EXCLUDED, "test_row_order": {"generator": "PCG64 permutation", "seed": SEED},
             "feature_dtype": "float64", "label_dtype": "uint8",
             "missing_definition": "Numeric feature blank, NaN or infinity; other field blank, -, NaN or null.",
             "normalization": "Population mean and standard deviation after training median imputation. "
                              "Entirely missing training columns use median zero; constant columns use scale one."}
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmpdir:
        stage = Path(tmpdir)
        serialized = {**model, **{k: model[k].tolist() for k in MODEL_ARRAYS}}
        write_json(stage / "model.json", serialized)
        write_json(stage / "metadata.json", audit)
        np.save(stage / "test_X.npy", x)
        np.save(stage / "test_y.npy", y)
        write_json(stage / "manifest.json", {name: sha256(stage / name) for name in FROZEN_FILES})
        for name in (*FROZEN_FILES, "manifest.json"):
            (stage / name).replace(directory / name)
    print(f"Frozen model with {len(FEATURES)} features, {train['rows']} training rows, "
          f"{test['rows']} held-out rows and {model['training']['iterations']} solver iterations.")


def reconstruct(csv_path, directory="artifacts"):
    """Recreate only raw ordered test arrays from the exact official CSV."""
    directory = Path(directory)
    require_official(csv_path, TEST)
    manifest = read_json(directory / "manifest.json")
    x, y, _ = read_split(csv_path)
    x, y = ordered_test(x, y)
    with TemporaryDirectory(dir=directory) as tmpdir:
        stage = Path(tmpdir)
        for name, values in (("test_X.npy", x), ("test_y.npy", y)):
            np.save(stage / name, values)
            if sha256(stage / name) != manifest[name]:
                raise ValueError(f"Reconstructed {name} differs from the original run")
        for name in ("test_X.npy", "test_y.npy"):
            (stage / name).replace(directory / name)
    load_prepared(directory)


def load_prepared(directory="artifacts"):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    if set(manifest) != set(FROZEN_FILES):
        raise ValueError("Incomplete artifact manifest")
    for name in FROZEN_FILES:
        if sha256(directory / name) != manifest[name]:
            raise ValueError(f"Frozen artifact hash mismatch: {name}")
    model = read_json(directory / "model.json")
    if model["feature_names"] != list(FEATURES) or model["threshold"] != reference.THRESHOLD:
        raise ValueError("Unexpected frozen feature order or threshold")
    for key in MODEL_ARRAYS:
        values = np.asarray(model[key], dtype=np.float64)
        if values.shape != (len(FEATURES),) or not np.isfinite(values).all():
            raise ValueError(f"Malformed model field: {key}")
        model[key] = values
    if not np.isfinite(model["intercept"]) or not np.all(model["scale"] > 0):
        raise ValueError("Invalid intercept or scale")
    x = np.load(directory / "test_X.npy", allow_pickle=False)
    y = np.load(directory / "test_y.npy", allow_pickle=False)
    if x.dtype != np.float64 or y.dtype != np.uint8 or y.ndim != 1 or x.shape != (len(y), len(FEATURES)):
        raise ValueError("Malformed frozen test arrays")
    return model, x, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--raw", default="data/raw")
    prep.add_argument("--out", default="artifacts")
    restore = commands.add_parser("reconstruct")
    restore.add_argument("--csv", required=True)
    restore.add_argument("--out", default="artifacts")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.raw, args.out)
    else:
        reconstruct(args.csv, args.out)
