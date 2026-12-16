"""One outer fold. All selection and stacking use development OOF scores only."""

from itertools import combinations
import numpy as np
from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from protocol import LABELS, MODELS, VIEWS, check, save, write_csv


def model(name, seed, y, trees):
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=trees,
            random_state=seed,
            n_jobs=1,
            learning_rate=0.05,
            class_weight="balanced",
            verbosity=-1,
        )
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=trees,
            random_state=seed,
            n_jobs=1,
            base_score=0.5,
            learning_rate=0.05,
            max_depth=6,
            tree_method="hist",
            scale_pos_weight=(len(y) - y.sum()) / y.sum(),
        )
    if name == "svm":
        return make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=seed),
        )
    if name == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=trees,
            depth=6,
            learning_rate=0.05,
            random_seed=seed,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
            bootstrap_type="Bayesian",
            leaf_estimation_iterations=1,
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=trees, random_state=seed, n_jobs=1, class_weight="balanced_subsample"
        )
    check(name == "R", name)
    return LogisticRegression()


def predict_views(xs, y, train, valid, names, seed, trees):
    probabilities = np.empty((len(valid), len(names), len(xs), len(LABELS)))
    for v, x in enumerate(xs):
        a, b = x[train], x[valid]
        for m, name in enumerate(names):
            for j, target in enumerate(y[train].T):
                clf = model(name, seed + 100 * v + 10 * m + j, target, trees)
                clf.fit(a, target)
                if name == "lightgbm":
                    probabilities[:, m, v, j] = clf.booster_.predict(b, num_threads=1)
                else:
                    probabilities[:, m, v, j] = clf.predict_proba(b)[:, 1]
    check(
        np.isfinite(probabilities).all() and probabilities.min() >= 0 and probabilities.max() <= 1,
        "Invalid probabilities",
    )
    return probabilities


def select(y, oof):
    ranked = []
    for size in range(1, len(MODELS) + 1):
        for cols in combinations(range(len(MODELS)), size):
            p = oof[:, cols].mean(axis=1)
            ranked.append(
                dict(
                    models="+".join(MODELS[i] for i in cols),
                    size=size,
                    f1=metrics.f1_score(y, p >= 0.5, average="macro", zero_division=0),
                    auc=metrics.roc_auc_score(y, p),
                    cols=cols,
                )
            )
    ranked.sort(key=lambda r: (-r["f1"], -r["auc"], r["size"], r["cols"]))
    a = next(r for r in ranked if r["size"] == 1)
    b = next(r for r in ranked if r["size"] > 1)
    for rank, row in enumerate(ranked, 1):
        row.update(rank=rank, selected="A" if row is a else "B" if row is b else "")
    return ranked, a["cols"], b["cols"]


def evaluate(y, p):
    z = p >= 0.5
    precision, recall, f1, _ = metrics.precision_recall_fscore_support(y, z, zero_division=0)
    scores = dict(
        F1=f1.mean(),
        Precision=precision.mean(),
        Sensitivity=recall.mean(),
        SubsetAccuracy=metrics.accuracy_score(y, z),
        MacroAUC=metrics.roc_auc_score(y, p),
        MicroAUC=metrics.roc_auc_score(y.ravel(), p.ravel()),
        MacroAP=metrics.average_precision_score(y, p),
        LRAP=metrics.label_ranking_average_precision_score(y, p),
        OneError=float(np.mean(y[np.arange(len(y)), p.argmax(1)] == 0)),
        RankingLoss=metrics.label_ranking_loss(y, p),
    )
    labels = [
        dict(
            label=k,
            F1=f1[j],
            Precision=precision[j],
            Sensitivity=recall[j],
            AUC=metrics.roc_auc_score(y[:, j], p[:, j]),
            AP=metrics.average_precision_score(y[:, j], p[:, j]),
        )
        for j, k in enumerate(LABELS)
    ]
    return scores, labels


def run_fold(out, ids, y, xs, outer, inner, seed, fold, trees=300):
    dev = np.flatnonzero(outer != fold)
    test = np.flatnonzero(outer == fold)
    check(
        np.array_equal(inner == 0, outer == fold) and set(inner[dev]) == set(range(1, 6)),
        "inner coverage",
    )
    key = seed * 100000 + fold * 10000
    views = np.full((len(dev), len(MODELS), len(VIEWS), len(LABELS)), np.nan)
    for j in range(1, 6):
        mask = inner[dev] == j
        views[mask] = predict_views(xs, y, dev[~mask], dev[mask], MODELS, key + j * 1000, trees)
    check(np.isfinite(views).all(), "OOF coverage")
    oof = views.mean(2)
    np.savez_compressed(
        out / "inner_oof.npz",
        ids=ids[dev],
        y=y[dev],
        inner=inner[dev],
        views=list(VIEWS),
        models=MODELS,
        labels=LABELS,
        view_probs=views,
        probs=oof,
    )
    ranks, a, b = select(y[dev], oof)
    write_csv(out / "ranking.csv", ranks)
    meta = [
        LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000).fit(oof[:, b, j], target)
        for j, target in enumerate(y[dev].T)
    ]
    save(
        out / "selection.json",
        dict(
            A=MODELS[a[0]],
            B=[MODELS[i] for i in b],
            meta={
                label: dict(coef=clf.coef_[0].tolist(), intercept=float(clf.intercept_[0]))
                for label, clf in zip(LABELS, meta)
            },
        ),
    )
    names = MODELS + ["R"]
    refit = predict_views(xs, y, dev, test, names, key, trees)
    base = refit.mean(2)
    results = {name: base[:, i] for i, name in enumerate(names)}
    results.update(
        A=base[:, a[0]],
        B=base[:, b].mean(1),
        C=np.column_stack([clf.predict_proba(base[:, b, j])[:, 1] for j, clf in enumerate(meta)]),
    )
    np.savez_compressed(
        out / "outer.npz",
        ids=ids[test],
        y=y[test],
        labels=LABELS,
        views=list(VIEWS),
        models=names,
        view_probs=refit,
        **results
    )
    overall, per_label, pairs = [], [], []
    for name, p in results.items():
        scores, labels = evaluate(y[test], p)
        overall.append(dict(method=name, **scores))
        per_label.extend(dict(method=name, **row) for row in labels)
    for left, right in combinations(results, 2):
        for j, label in enumerate(LABELS):
            p, q = results[left][:, j], results[right][:, j]
            e, f = (p >= 0.5) != y[test, j], (q >= 0.5) != y[test, j]
            pairs.append(
                dict(
                    left=left,
                    right=right,
                    label=label,
                    pearson=np.corrcoef(p, q)[0, 1] if p.std() and q.std() else None,
                    error_jaccard=(e & f).sum() / (e | f).sum() if (e | f).any() else None,
                )
            )
    write_csv(out / "metrics.csv", overall)
    write_csv(out / "labels.csv", per_label)
    write_csv(out / "pairs.csv", pairs)
