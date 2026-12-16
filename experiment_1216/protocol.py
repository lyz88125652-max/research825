"""Frozen settings and data checks for the December 16 experiment."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "MvAl-MFP(prior_research)"
LABELS = "AAP ABP ACP AIP AVP CPP PBP QSP".split()
VIEWS = dict(AAC=20, DP=602, DR=1220, KSCTriad=343, Onehot=4200, PAAC=25)
MODELS = ["lightgbm", "xgboost", "svm", "catboost", "rf"]
SEEDS = [42, 12, 1, 2, 3, 231, 34, 412, 521, 2026]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(file):
    with file.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
        return h.hexdigest()


def write_csv(file, rows):
    rows = iter(rows)
    first = next(rows)
    with file.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def save(file, data):
    file.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def dataset():
    raw = PRIOR / "RawData/PPTPP"
    fasta = (raw / "sequence.fasta").read_text().splitlines()
    ids = [line.removeprefix(">") for line in fasta[::2]]
    seq = fasta[1::2]
    check(
        ids == [f"PPTPP_Protein_{i:05}" for i in range(1, 4387)]
        and all(line.startswith(">") for line in fasta[::2]),
        "FASTA ID order",
    )
    check(
        len(seq) == len(set(seq)) == 4386
        and all(6 <= len(s) <= 200 and set(s) <= set("ACDEFGHIKLMNPQRSTVWY") for s in seq),
        "FASTA audit",
    )
    with (raw / "labels.csv").open(encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        check(next(reader) == [""] + ["_" + k for k in LABELS], "label order")
        rows = np.array(list(reader), dtype=int)
    y = rows[:, 1:]
    check(
        np.array_equal(rows[:, 0], np.arange(len(ids)))
        and np.isin(y, [0, 1]).all()
        and np.array_equal(y, np.loadtxt(PRIOR / "dataset/PPTPP/labels.txt")),
        "label mismatch",
    )
    check(
        y.sum(0).tolist() == [135, 981, 367, 1678, 604, 462, 104, 179]
        and np.bincount(y.sum(1)).tolist() == [0, 4279, 90, 17],
        "Tables 1–2 mismatch",
    )
    return np.array(ids), seq, y


def prepare(out):
    ids, seq, y = dataset()
    write_csv(
        out / "dataset.csv",
        (dict(id=i, sequence=s, **dict(zip(LABELS, row))) for i, s, row in zip(ids, seq, y)),
    )
    example = sorted((PRIOR / "dataset/example").glob("*.txt"))
    example = [p for p in example if p.name != "labels.txt"]
    names = [example[i].stem for i in [0, 2, 4, 5, 6, 7]]
    check(names == list(VIEWS), "go.sh / example names mismatch")
    shapes = {p.stem: list(np.loadtxt(p).shape) for p in example}
    check(all(shapes[k][1] == d for k, d in VIEWS.items()), "Table 3 mismatch")
    partitions, audit = {}, []
    for seed in SEEDS:
        outer = np.zeros(len(y), int)
        inner = np.zeros((5, len(y)), int)
        for f, (dev, test) in enumerate(KFold(5, shuffle=True, random_state=seed).split(y), 1):
            outer[test] = f
            strat = MultilabelStratifiedKFold(5, shuffle=True, random_state=seed * 100 + f)
            for j, (train, val) in enumerate(strat.split(dev, y[dev]), 1):
                inner[f - 1, dev[val]] = j
                for role, idx in [("train", dev[train]), ("valid", dev[val])]:
                    audit.append(counts(y, seed, f, j, role, idx))
            audit.append(counts(y, seed, f, 0, "test", test))
        check(
            (outer > 0).all() and np.array_equal(inner == 0, outer == np.arange(1, 6)[:, None]),
            "fold coverage",
        )
        partitions[f"outer_{seed}"] = outer
        partitions[f"inner_{seed}"] = inner
    check(len({partitions[f"outer_{s}"].tobytes() for s in SEEDS}) == 10, "duplicate partitions")
    np.savez_compressed(out / "splits.npz", ids=ids, **partitions)
    write_csv(
        out / "splits.csv",
        (
            dict(
                seed=s,
                id=i,
                outer_test=partitions[f"outer_{s}"][n],
                **{
                    f"inner_for_outer_{j+1}": v
                    for j, v in enumerate(partitions[f"inner_{s}"][:, n])
                },
            )
            for s in SEEDS
            for n, i in enumerate(ids)
        ),
    )
    write_csv(out / "label_counts.csv", audit)
    save(
        out / "audit.json",
        dict(
            n=len(ids),
            labels=LABELS,
            counts=y.sum(0).tolist(),
            cardinality=np.bincount(y.sum(1)).tolist(),
            seed=SEEDS,
            views=VIEWS,
            example_shapes=shapes,
            mapping="FASTA number = CSV index + 1; order inferred; both label matrices identical",
            splits=digest(out / "splits.npz"),
            data=digest(out / "dataset.csv"),
        ),
    )
    return ids, seq, y


def counts(y, seed, f, j, role, idx):
    total = y[idx].sum(0)
    check(((0 < total) & (total < len(idx))).all(), f"missing class: {seed}/{f}/{j}/{role}")
    return dict(seed=seed, outer=f, inner=j, role=role, n=len(idx), **dict(zip(LABELS, total)))


def feature_sources(folder):
    external = [k for k in VIEWS if (folder / (k + ".txt")).is_file()]
    if not external:
        return {}
    metadata = json.loads((folder / "sources.json").read_text())
    check(all(k in metadata for k in external), "Missing feature provenance")
    return {k: metadata[k] for k in external}


def features(ids, seq, folder, reconstructed):
    """Each matrix must have independently documented row identity and provenance."""
    missing = [k for k in VIEWS if k not in reconstructed and not (folder / (k + ".txt")).exists()]
    check(not missing, "全件の特徴量が未配置: " + ", ".join(missing))
    info = feature_sources(folder)
    arrays = []
    for k, d in VIEWS.items():
        if not (folder / (k + ".txt")).exists():
            check(reconstructed[k].shape == (len(ids), d) and np.isfinite(reconstructed[k]).all(), k)
            arrays.append(reconstructed[k])
            continue
        source = info[k]
        check(
            source["origin"].strip()
            and source["uses_labels"] is False
            and source["uses_cohort_statistics"] is False,
            f"{k}: extraction audit",
        )
        with (folder / source["rows"]).open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        order = {r["id"]: j for j, r in enumerate(rows)}
        check(
            len(rows) == len(order) == len(ids)
            and set(ids) == set(order)
            and all(rows[order[i]]["sequence"] == s for i, s in zip(ids, seq)),
            f"{k}: ID mismatch",
        )
        x = np.loadtxt(folder / (k + ".txt"))
        check(x.shape == (len(ids), d) and np.isfinite(x).all(), f"{k}: invalid matrix")
        aligned = x[[order[i] for i in ids]]
        example = np.loadtxt(PRIOR / "dataset/example" / (k + ".txt"))
        check(np.allclose(aligned[:10], example, rtol=1e-6, atol=1e-8), f"{k}: example mismatch")
        arrays.append(aligned)
    return arrays
