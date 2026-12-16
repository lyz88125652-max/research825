"""Run from research825 with python experiment_1216/main.py prepare|pilot|run|report."""

import csv
import argparse
import json
import os
import re
import resource
import sys
import time
from importlib.metadata import version
from tempfile import TemporaryDirectory

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from threadpoolctl import threadpool_limits
from protocol import (
    HERE,
    feature_sources,
    LABELS,
    MODELS,
    SEEDS,
    VIEWS,
    Path,
    check,
    dataset,
    digest,
    features,
    prepare,
    save,
)
from learning import run_fold
from encode import reconstruct
from report import summarize


def hashes(folder):
    return {p.name: digest(p) for p in folder.iterdir() if p.is_file() and p.name not in {"done.json", ".DS_Store"} and not p.name.startswith("~$")}


def atomic_directory(dest, build):
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "work"
        folder.mkdir()
        build(folder)
        save(folder / "done.json", hashes(folder))
        folder.rename(dest)


def verify(folder):
    check(
        hashes(folder) == json.loads((folder / "done.json").read_text()),
        "Changed files: " + str(folder),
    )


def execute(stage, run):
    run.mkdir(parents=True, exist_ok=True)
    prepared = run / "prepared"
    if not prepared.exists():
        atomic_directory(prepared, prepare)
    verify(prepared)
    check(json.loads((prepared / "audit.json").read_text())["views"] == VIEWS,
          "View set changed. Use a new --run-id.")
    ids, seq, y = dataset()
    with (prepared / "dataset.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    check(
        [row["id"] for row in rows] == ids.tolist()
        and [row["sequence"] for row in rows] == seq
        and np.array_equal(y, [[int(row[k]) for k in LABELS] for row in rows]),
        "Source data changed. Use a new --run-id.",
    )
    with np.load(prepared / "splits.npz") as saved:
        splits = {k: saved[k] for k in saved.files}
    check(np.array_equal(ids, splits["ids"]), "ID order")
    generated = run / "encoded"
    if not generated.exists():
        atomic_directory(generated, lambda out: reconstruct(out, ids, seq, y))
    verify(generated)
    check(
        json.loads((generated / "verification.json").read_text())["code"]
        == digest(HERE / "encode.py"),
        "Encoder changed. Use a new run ID.",
    )
    with np.load(generated / "six_views.npz") as stored:
        check(np.array_equal(stored["ids"], ids), "Feature order")
        reconstructed = {k: stored[k] for k in stored.files if k != "ids"}
    folder = HERE / "features"
    if stage == "prepare":
        print(prepared, "Rows:", len(ids), "Seeds:", len(SEEDS))
        missing = [
            k + ".txt"
            for k in VIEWS
            if k not in reconstructed and not (folder / (k + ".txt")).is_file()
        ]
        if missing:
            print("Waiting for full views:", missing)
        else:
            features(ids, seq, folder, reconstructed)
            print(f"Verified {len(VIEWS)} feature matrices")
        return

    paths = [(s, f, run / f"seed_{s}_fold_{f}") for s in SEEDS for f in range(1, 6)]
    if stage == "report":
        check((run / "settings.json").exists(), "No trained folds")
        for _, _, path in paths:
            verify(path)
        summarize(paths, run / "summary")
        return
    xs = features(ids, seq, folder, reconstructed)
    settings = dict(
        seeds=SEEDS,
        models=MODELS,
        views=VIEWS,
        labels=LABELS,
        threshold=0.5,
        folds=[5, 5],
        trees=300,
        threads=1,
        selection=["-MacroF1", "-MacroAUC", "size", "model_order"],
        meta=dict(C=1, solver="lbfgs", max_iter=1000, penalty="l2", fit_intercept=True),
        inputs=hashes(prepared),
        sources=feature_sources(folder),
        encoded=hashes(generated),
        files={
            k: digest(folder / (k + ".txt")) for k in VIEWS if (folder / (k + ".txt")).is_file()
        },
        versions={
            k: version(k)
            for k in [
                "numpy",
                "scikit-learn",
                "iterative-stratification",
                "lightgbm",
                "catboost",
                "xgboost",
                "pandas",
            ]
        },
        code={p.name: digest(p) for p in HERE.glob("*.py") if not p.name.startswith("test_")},
    )
    settings["row_hashes"] = {k: digest(folder / v["rows"]) for k, v in settings["sources"].items()}
    config = run / "settings.json"
    if config.exists():
        check(
            json.loads(config.read_text()) == settings,
            "Protocol or input changed. Use a new --run-id.",
        )
    else:
        check(stage == "pilot", "Run pilot first")
        save(config, settings)
    if stage == "run":
        check(paths[0][2].exists(), "Complete pilot first")
    for s, f, dest in paths[:1] if stage == "pilot" else paths:
        if dest.exists():
            verify(dest)
            continue
        print("Starting", dest.name, flush=True)

        def fit(out):
            start = time.monotonic()
            with threadpool_limits(limits=1):
                run_fold(out, ids, y, xs, splits[f"outer_{s}"], splits[f"inner_{s}"][f - 1], s, f)
            elapsed = time.monotonic() - start
            memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            save(
                out / "runtime.json",
                dict(
                    seconds=elapsed,
                    peak_rss_bytes=memory if sys.platform == "darwin" else memory * 1024,
                    estimated_49_folds_seconds=elapsed * 49 if stage == "pilot" else None,
                ),
            )

        atomic_directory(dest, fit)
    if stage == "run":
        summarize(paths, run / "summary")
    else:
        print((paths[0][2] / "runtime.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "pilot", "run", "report"])
    parser.add_argument("--run-id", default="20261216_6views")
    args = parser.parse_args()
    check(re.fullmatch("[a-zA-Z0-9_-]+", args.run_id), "Invalid run ID")
    try:
        execute(args.stage, HERE / "results" / args.run_id)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
