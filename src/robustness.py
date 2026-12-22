"""Do the 2015-2025 findings depend on the choices made? (2026 is not read here.)"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analyze import sample, corr_table, r_gap, fit, predict, rmse, boot, STATS, OUT
from build_halves import load_pa, halves, line, SEASONS

ASG = {2015: "07-14", 2016: "07-12", 2017: "07-11", 2018: "07-17", 2019: "07-09", 2021: "07-13",
       2022: "07-19", 2023: "07-11", 2024: "07-16", 2025: "07-15"}


def main():
    pas = {s: load_pa(s) for s in SEASONS if s < 2026}
    cuts = {
        "June 30 (main)": lambda d, s: halves(d),
        "All-Star break": lambda d, s: halves(d, ASG[s], ASG[s]),   # no games that day
        "July 31 deadline": lambda d, s: halves(d, "07-31", "08-01"),
    }
    res = {}
    for name, f in cuts.items():
        t = pd.concat([f(d, s) for s, d in pas.items()], ignore_index=True)
        for m in ([200, 100, 150, 250] if "main" in name else [150] if "July" in name else [200]):
            x = sample(t, m)
            res[f"{name}, {m}+ PA"] = dict(n=len(x), r=corr_table(x), x_minus_w=r_gap(x))
        if "main" in name:
            main_t = t

    # does last year's full-season line add to this year's first half?
    prev = pd.concat([line(d)[["pa", "woba", "xwoba"]].assign(season=s + 1).reset_index() for s, d in pas.items()])
    prev = prev[prev.pa >= 200]
    for c in ["woba", "xwoba"]:
        prev[f"c_prev_{c}"] = prev[c] - prev.groupby("season")[c].transform("mean")
    d = sample(main_t).merge(prev[["batter", "season", "c_prev_woba", "c_prev_xwoba"]], on=["batter", "season"])
    y, sets = d.y.to_numpy(), {"xwOBA": ["xwoba"], "xwOBA + last year's xwOBA": ["xwoba", "prev_xwoba"],
                               "last year's xwOBA only": ["prev_xwoba"]}
    err = {}
    for m, f in sets.items():
        p = np.empty(len(d))
        for s in d.season.unique():
            te = (d.season == s).to_numpy()
            p[te] = predict(d[te], f, fit(d[~te], f))
        err[m] = y - p
    xo = err["xwOBA"]
    res["prior season"] = dict(n=len(d), models={m: dict(
        rmse=rmse(e), coef=fit(d, sets[m]).tolist(),
        ci_vs_xwoba=boot(d, lambda i, e=e: rmse(e[i]) - rmse(xo[i]), 2000)) for m, e in err.items()})
    (OUT / "robustness.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
