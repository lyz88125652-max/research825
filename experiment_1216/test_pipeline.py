"""Synthetic regression test. Never touches the experiment directories."""

import json
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from report import summarize
from learning import run_fold, select
from protocol import Path, VIEWS, MODELS, LABELS


def test_fold():
    rng = np.random.default_rng(49)
    y = rng.integers(0, 2, (150, 8))
    y[y.sum(1) == 0, 0] = 1
    xs = [rng.normal(size=(150, 4)) for _ in VIEWS]
    ids = np.arange(150)
    outer = ids % 5 + 1
    inner = np.where(outer == 1, 0, ids // 5 % 5 + 1)
    with TemporaryDirectory() as folder:
        out = Path(folder)
        run_fold(out, ids, y, xs, outer, inner, 42, 1, trees=2)
        selection = json.loads((out / "selection.json").read_text())
        with np.load(out / "inner_oof.npz") as train, np.load(out / "outer.npz") as test:
            assert not np.intersect1d(train["ids"], test["ids"]).size
            assert train["view_probs"].shape == (120, 5, 6, 8)
            assert test["view_probs"].shape == (30, 6, 6, 8)
            np.testing.assert_allclose(train["probs"], train["view_probs"].mean(2))
            np.testing.assert_allclose(test["A"], test[selection["A"]])
            p = np.stack([test[k] for k in selection["B"]], axis=1)
            np.testing.assert_allclose(test["B"], p.mean(1))
            for j, label in enumerate(LABELS):
                params = selection["meta"][label]
                logit = p[:, :, j] @ params["coef"] + params["intercept"]
                np.testing.assert_allclose(test["C"][:, j], 1 / (1 + np.exp(-logit)))
        ranks, a, b = select(y, np.full((len(y), len(MODELS), 8), 0.5))
        assert len(ranks) == 31 and a == (0,) and b == (0, 1)
        # Replay one synthetic fold to test grouping and counts, not model quality.
        summary = out / "summary"
        summarize([(s, f, out) for s in range(10) for f in range(1, 6)], summary)
        assert len(pd.read_csv(summary / "2_ranking.csv")) == 1550
        assert (pd.read_csv(summary / "3_primary_fold_summary.csv")["count"] == 50).all()
        assert (pd.read_csv(summary / "3_primary_seed_summary.csv")["count"] == 10).all()
        counts = pd.read_csv(summary / "5_counts.csv")
        assert (counts[["improved", "worse", "tied"]].sum(axis=1) == 50).all()
        print("Synthetic fold and aggregation OK")


if __name__ == "__main__":
    test_fold()
