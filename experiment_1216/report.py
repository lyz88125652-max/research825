"""Summaries of completed outer folds only."""

import pandas as pd
from protocol import MODELS, check

REFERENCE = {
    "MacroAUC": (0.902, 0.010),
    "MicroAUC": (0.935, 0.006),
    "APS_unspecified": (0.677, 0.017),
    "OneError": (0.232, 0.014),
    "RankingLoss": (0.082, 0.007),
}


def summarize(folders, out):
    out.mkdir(exist_ok=True)

    def export(name, frame):
        frame.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")

    def load(name):
        return pd.concat(
            [
                pd.read_csv(folder / (name + ".csv")).assign(seed=s, fold=f)
                for s, f, folder in folders
            ],
            ignore_index=True,
        )

    def stats(name, frame, keys, metrics):
        export(name + "_fold", frame)
        by_seed = frame.groupby(keys + ["seed"])[metrics].mean().reset_index()
        export(name + "_seed", by_seed)
        for scope, source in [("fold", frame), ("seed", by_seed)]:
            long = source.melt(id_vars=keys, value_vars=metrics, var_name="metric")
            summary = (
                long.groupby(keys + ["metric"]).value.agg(["mean", "std", "count"]).reset_index()
            )
            export(name + "_" + scope + "_summary", summary)

    results = load("metrics")
    check(not results.duplicated(["seed", "fold", "method"]).any(), "duplicate scores")
    core = ["F1", "Precision", "Sensitivity"]
    common = ["MacroAUC", "MicroAUC", "MacroAP", "LRAP", "OneError", "RankingLoss"]
    index = ["method", "seed", "fold"]
    stats("1_models", results[results.method.isin(MODELS)][index + core], ["method"], core)
    ranking = load("ranking")
    export("2_ranking", ranking)
    selected = (
        ranking.dropna(subset=["selected"])
        .groupby(["selected", "models"])
        .size()
        .reset_index(name="count")
    )
    selected["frequency"] = selected["count"] / len(folders)
    export("2_selection", selected)
    methods = results[results.method.isin(list("ABCR"))]
    primary = core + ["SubsetAccuracy"]
    stats("3_primary", methods[index + primary], ["method"], primary)
    stats("4_common", methods[index + common], ["method"], common)
    export(
        "4_Peng_Table4_Best7",
        pd.DataFrame(
            [
                dict(
                    metric=k,
                    mean=v[0],
                    reported_spread=v[1],
                    source="https://doi.org/10.3390/cimb47080628",
                )
                for k, v in REFERENCE.items()
            ]
        ),
    )
    scores = methods.set_index(["method", "seed", "fold"])[primary + common]
    changes = pd.concat(
        [
            (scores.loc[l] - scores.loc[r]).reset_index().assign(pair=l + "-" + r)
            for l, r in ["BA", "CB", "BR", "CR"]
        ],
        ignore_index=True,
    )
    stats("5_differences", changes, ["pair"], primary + common)
    long = changes.melt(id_vars=["pair", "seed", "fold"])
    gain = long.value.where(~long.variable.isin(["OneError", "RankingLoss"]), -long.value)
    export(
        "5_counts",
        long.assign(improved=gain > 0, worse=gain < 0, tied=gain == 0)
        .groupby(["pair", "variable"])[["improved", "worse", "tied"]]
        .sum()
        .reset_index(),
    )
    stats("6_labels", load("labels"), ["method", "label"], core + ["AUC", "AP"])
    stats("6_pairs", load("pairs"), ["left", "right", "label"], ["pearson", "error_jaccard"])
