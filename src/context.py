"""Descriptive numbers for the memo. Runs after `test`; nothing here changes a model."""
import json
import numpy as np
import pandas as pd
from analyze import ROOT, OUT, LOCK, sample, predict, corr_table, r_gap, rmse

t = pd.read_csv(ROOT / "data" / "halves.csv")
lock = json.loads(LOCK.read_text())["models"]
d = sample(t)
for m, c in {"wOBA": "p_w", "xwOBA": "p_x"}.items():
    d[c] = predict(d, lock[m]["features"], np.array(lock[m]["coef"])) + d.lg_1
d["gap"] = d.woba_1 - d.xwoba_1
res = {}
for name, g in {"2015-2025": d[d.season < 2026], "2026": d[d.season == 2026]}.items():
    for side, q in {"too good": g[g.gap >= .030], "too bad": g[g.gap <= -.030]}.items():
        res[f"{name} looked {side}"] = dict(
            n=len(q), **q[["woba_1", "xwoba_1", "woba_2", "p_w", "p_x"]].mean().round(4).to_dict(),
            declined=int((q.woba_2 < q.woba_1).sum()), miss_woba=rmse(q.woba_2 - q.p_w), miss_xwoba=rmse(q.woba_2 - q.p_x))
res["all 11 seasons"] = dict(n=len(d), r=corr_table(d), x_minus_w=r_gap(d))
x = d[d.season < 2026].xwoba_1.corr(d[d.season < 2026].woba_2)
z = (np.arctanh(d[d.season == 2026].xwoba_1.corr(d[d.season == 2026].woba_2)) - np.arctanh(x)) * np.sqrt((d.season == 2026).sum() - 3)
res["2026 vs earlier r, z"] = float(z)
res["league"] = d[d.season == 2026][["lg_1", "woba_2"]].mean().to_dict()
who = ["Luis Arraez", "Ernie Clement", "TJ Rumfield", "Brandon Nimmo", "Corey Seager", "Zack Gelof"]
h = t[t.name.isin(who) & (t.pa_1 >= 150)]
(OUT / "context.json").write_text(json.dumps(res, indent=1, default=float))
if __name__ == "__main__":
    print(json.dumps(res, indent=1, default=float))
    print(h.assign(gap1=h.woba_1 - h.xwoba_1, gap2=h.woba_2 - h.xwoba_2)[["name", "season", "pa_1", "woba_1", "xwoba_1", "gap1", "gap2", "woba_2"]].sort_values(["name", "season"]).round(3).to_string())
    print(d[d.season == 2026][["name", "p_w", "p_x", "woba_2"]].merge(pd.read_csv(OUT / "flagged_2026.csv")[["name"]]).round(3).to_string())
    print("bad names:", t.name.dropna()[t.name.dropna().str.contains("\ufffd|Ã")].unique()[:5], "missing names in sample:", d.name.isna().sum())
