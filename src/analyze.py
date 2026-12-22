"""Which first-half stats predict second-half wOBA?

  python src/analyze.py build   2015-2025 only: replicate the study, choose a model, lock it
  python src/analyze.py test    score the locked model on 2026

`build` never reads 2026 rows. `test` refuses to run without the lock file.
"""
import json, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
LOCK = OUT / "locked_model.json"
TEST = 2026
MIN_PA = 200
MODELS = {  # fixed before looking at any result
    "No stats (league average)": [],
    "wOBA": ["woba"], "xwOBA": ["xwoba"], "Strikeout rate": ["k"], "Walk rate": ["bb"],
    "K + BB": ["k", "bb"], "wOBA + xwOBA": ["woba", "xwoba"],
    "xwOBA + K + BB": ["xwoba", "k", "bb"],
    "wOBA + xwOBA + K + BB": ["woba", "xwoba", "k", "bb"],
}
# Added after the 2015-2025 robustness run and before 2026 was scored. Only hitters with
# 200+ PA last season; both models are fitted on, and compared on, those same hitters.
PRIOR = {"xwOBA (same hitters)": ["xwoba"], "xwOBA + last season's xwOBA": ["xwoba", "prev_xwoba"]}
COMBOS = [m for m, f in MODELS.items() if len(f) > 1]
STATS = ["woba", "xwoba", "k", "bb"]


def sample(t, min_pa=MIN_PA):
    """Hitters with min_pa in both halves. Each first-half stat is measured against that
    year's first-half qualifiers, which a team would know on July 1."""
    t = t.copy()
    first = t[t.pa_1 >= min_pa]
    for s in STATS:
        t[f"c_{s}"] = t[f"{s}_1"] - t["season"].map(first.groupby("season")[f"{s}_1"].mean())
    t["lg_1"] = t["season"].map(first.groupby("season")["woba_1"].mean())
    t = t[(t.pa_1 >= min_pa) & (t.pa_2 >= min_pa)].copy()
    t["y"] = t["woba_2"] - t["lg_1"]
    return t.reset_index(drop=True)


def fit(d, feats):
    X = np.column_stack([np.ones(len(d))] + [d[f"c_{f}"] for f in feats])
    return np.linalg.lstsq(X, d["y"].to_numpy(), rcond=None)[0]


def predict(d, feats, b):
    return np.column_stack([np.ones(len(d))] + [d[f"c_{f}"] for f in feats]) @ b


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def r(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def boot(d, fn, n=4000, seed=1):
    """95% interval, resampling whole players so repeat seasons stay together."""
    rng = np.random.default_rng(seed)
    who = pd.factorize(d["batter"])[0]
    order = np.argsort(who, kind="stable")
    size = np.bincount(who)
    start = np.concatenate([[0], np.cumsum(size)[:-1]])
    v = np.empty(n)
    for j in range(n):
        pick = rng.integers(0, len(size), len(size))
        reps = size[pick]
        offs = np.arange(reps.sum()) - np.repeat(np.cumsum(reps) - reps, reps)
        v[j] = fn(order[np.repeat(start[pick], reps) + offs])
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def corr_table(d):
    y = d.woba_2.to_numpy()
    return {s: r(d[f"{s}_1"], y) for s in STATS}


def r_gap(d):
    y, w, x = d.woba_2.to_numpy(), d.woba_1.to_numpy(), d.xwoba_1.to_numpy()
    return dict(gap=r(x, y) - r(w, y), ci=boot(d, lambda i: r(x[i], y[i]) - r(w[i], y[i])))


def build(t):
    t = t[t.season < TEST]
    d = sample(t)
    res = {"n_train": len(d), "n_by_season": d.season.value_counts().sort_index().to_dict()}
    e1, e2 = d[d.season <= 2017], d[d.season >= 2018]
    res["replication"] = {k: dict(n=len(x), r=corr_table(x), x_minus_w=r_gap(x))
                          for k, x in {"2015-2017": e1, "2018-2025": e2, "2015-2025": d}.items()}
    res["by_season"] = {int(s): corr_table(g) for s, g in d.groupby("season")}

    # leave one season out: every hitter is predicted by a model that never saw his season
    pred = {m: np.empty(len(d)) for m in MODELS}
    for s in d.season.unique():
        te = (d.season == s).to_numpy()
        for m, f in MODELS.items():
            pred[m][te] = predict(d[te], f, fit(d[~te], f))
    y = d.y.to_numpy()
    base, xo = y - pred["No stats (league average)"], y - pred["xwOBA"]
    cv = {}
    for m in MODELS:
        e = y - pred[m]
        cv[m] = dict(rmse=rmse(e), r=r(pred[m], y) if MODELS[m] else None,
                     gain_vs_none=1 - np.mean(e**2) / np.mean(base**2),
                     rmse_minus_xwoba=rmse(e) - rmse(xo),
                     ci_vs_xwoba=boot(d, lambda i, e=e: rmse(e[i]) - rmse(xo[i]), 2000),
                     seasons_beating_xwoba=int(sum(rmse(e[g]) < rmse(xo[g])
                                                   for g in d.groupby("season").indices.values())))
    res["cv"] = cv
    best = min(COMBOS, key=lambda m: cv[m]["rmse"])
    res["chosen_combo"] = best
    # how high could r go? share of second-half wOBA spread that is not PA-to-PA luck
    # (spread is measured within season, so league-wide swings do not count as talent)
    within = d.woba_2 - d.groupby("season")["woba_2"].transform("mean")
    var2, noise = float((within**2).sum() / (len(d) - d.season.nunique())), float(d.noise_2.mean())
    res["luck"] = dict(sd_2h=var2**.5, sd_noise=noise**.5, ceiling_r=(1 - noise / var2)**.5)
    adj = d.copy()   # same correlations with season averages removed
    for c in [f"{s}_1" for s in STATS] + ["woba_2"]:
        adj[c] = d[c] - d.groupby("season")[c].transform("mean")
    res["within_season_r"] = corr_table(adj)
    has_prev = d[d.c_prev_xwoba.notna()]
    LOCK.write_text(json.dumps(dict(
        locked_at=datetime.now().isoformat(timespec="seconds"), train_seasons=sorted(map(int, d.season.unique())),
        chosen_combo=best, models={m: dict(features=f, coef=fit(d, f).tolist()) for m, f in MODELS.items()},
        prior_models={m: dict(features=f, coef=fit(has_prev, f).tolist()) for m, f in PRIOR.items()},
        flag_rule="five largest first-half gaps, wOBA minus xwOBA, in each direction"), indent=1))
    (OUT / "build_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def test(t):
    if not LOCK.exists():
        sys.exit("No locked model. Run build first.")
    lock = json.loads(LOCK.read_text())
    d = sample(t[t.season == TEST])
    y = d.y.to_numpy()
    p = {m: predict(d, v["features"], np.array(v["coef"])) for m, v in lock["models"].items()}
    res = {"n": len(d), "chosen_combo": lock["chosen_combo"], "r": corr_table(d), "x_minus_w": r_gap(d), "models": {}}
    base, xo = y - p["No stats (league average)"], y - p["xwOBA"]
    for m in p:
        e = y - p[m]
        res["models"][m] = dict(rmse=rmse(e), r=r(p[m], y) if lock["models"][m]["features"] else None,
                                gain_vs_none=1 - np.mean(e**2) / np.mean(base**2),
                                rmse_minus_xwoba=rmse(e) - rmse(xo),
                                ci_vs_xwoba=boot(d, lambda i, e=e: rmse(e[i]) - rmse(xo[i])),
                                ci_vs_none=boot(d, lambda i, e=e: rmse(e[i]) - rmse(base[i])))
    q = d[d.c_prev_xwoba.notna()].reset_index(drop=True)
    yq = q.y.to_numpy()
    e1, e2 = [yq - predict(q, v["features"], np.array(v["coef"])) for v in lock["prior_models"].values()]
    res["prior"] = dict(n=len(q), rmse_xwoba=rmse(e1), rmse_with_last=rmse(e2),
                        r_xwoba=r(yq - e1, yq), r_with_last=r(yq - e2, yq), diff=rmse(e2) - rmse(e1),
                        ci=boot(q, lambda i: rmse(e2[i]) - rmse(e1[i])))
    # hitters flagged from first-half numbers alone, then followed
    d["gap"] = d.woba_1 - d.xwoba_1
    big = d[d.gap.abs() >= .030]
    res["flags"] = {side: dict(n=len(g), woba_1=g.woba_1.mean(), xwoba_1=g.xwoba_1.mean(), woba_2=g.woba_2.mean(),
                               nearer_xwoba=int(((g.woba_2 - g.xwoba_1).abs() < (g.woba_2 - g.woba_1).abs()).sum()))
                    for side, g in {"looked too good": big[big.gap > 0], "looked too bad": big[big.gap < 0]}.items()}
    top = pd.concat([d.nlargest(5, "gap"), d.nsmallest(5, "gap")])
    top[["name", "pa_1", "woba_1", "xwoba_1", "pa_2", "woba_2", "xwoba_2"]].to_csv(OUT / "flagged_2026.csv", index=False)
    for m, c in {"wOBA": "pred_woba", "xwOBA": "pred_xwoba", lock["chosen_combo"]: "pred_combo"}.items():
        d[c] = p[m] + d.lg_1
    d.to_csv(OUT / "test_2026_predictions.csv", index=False)
    (OUT / "test_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    {"build": build, "test": test}[sys.argv[1]](pd.read_csv(ROOT / "data" / "halves.csv"))
