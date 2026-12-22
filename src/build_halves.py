"""Turn plate appearances into first-half / second-half hitter lines."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEASONS = [2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026]
W = {"walk": .7, "hit_by_pitch": .7, "single": .9, "double": 1.25, "triple": 1.6, "home_run": 2.0}
K = {"strikeout", "strikeout_double_play", "strikeout_triple_play"}
WALK = {"walk", "intent_walk"}
SAC_BUNT = {"sac_bunt", "sac_bunt_double_play"}
OUT_IN_PLAY = {"field_out", "double_play", "triple_play", "force_out", "fielders_choice",
               "fielders_choice_out", "grounded_into_double_play", "sac_fly",
               "sac_fly_double_play", "field_error"}
PA_EVENTS = set(W) | K | WALK | SAC_BUNT | OUT_IN_PLAY | {"catcher_interf"}


def load_pa(season):
    d = pd.read_parquet(ROOT / "data" / "pa" / f"pa_{season}.parquet")
    d = d[d["events"].isin(PA_EVENTS)].copy()
    ev = d["events"].astype(str)
    # Standard wOBA: intentional walks, sac bunts and interference are left out of the
    # denominator; reaching on an error counts as an out.
    d["den"] = (~ev.isin({"intent_walk", "catcher_interf"} | SAC_BUNT)).astype(float)
    d["num"] = ev.map(W).fillna(0.0).astype(float) * d["den"]
    est = pd.to_numeric(d["estimated_woba_using_speedangle"], errors="coerce").astype(float)
    bip = ev.isin(OUT_IN_PLAY | {"single", "double", "triple", "home_run"})
    d["untracked"] = (bip & est.isna()).astype(float)
    # Balls in play use expected value; strikeouts, walks and HBP use the actual value.
    # An untracked ball in play has no expected value, so it falls back to the actual one.
    d["xnum"] = np.where(bip, est.fillna(d["num"]), d["num"]) * d["den"]
    d["bip"] = bip.astype(float)
    d["k"] = ev.isin(K).astype(float)
    d["bb"] = ev.isin(WALK).astype(float)
    d["num2"] = d["num"] ** 2
    d["season"] = season
    return d


def line(d):
    g = d.groupby("batter")[["den", "num", "num2", "xnum", "k", "bb", "bip", "untracked"]].sum()
    pa = d.groupby("batter").size()
    return pd.DataFrame({
        "pa": pa, "woba": g.num / g.den, "xwoba": g.xnum / g.den,
        "k": g.k / pa, "bb": g.bb / pa,
        # sampling variance of this line's wOBA, from its own PA-to-PA spread
        "noise": (g.num2 / g.den - (g.num / g.den) ** 2) / g.den,
        "untracked": g.untracked / g.bip})


def halves(d, end_first="06-30", start_second="07-01", stop="12-31"):
    yr = int(d["season"].iloc[0])
    date = d["game_date"]
    a = line(d[date <= f"{yr}-{end_first}"]).add_suffix("_1")
    b = line(d[(date >= f"{yr}-{start_second}") & (date <= f"{yr}-{stop}")]).add_suffix("_2")
    t = a.join(b, how="outer")
    t["season"] = yr
    return t.reset_index()


def names():
    f = pd.concat([pd.read_csv(ROOT / "data" / f"savant_{s}.csv") for s in SEASONS
                   if (ROOT / "data" / f"savant_{s}.csv").exists()])
    col = [c for c in f.columns if "name" in c][0]
    f["name"] = f[col].str.split(", ").str[::-1].str.join(" ")
    return f.drop_duplicates("player_id", keep="last").set_index("player_id")["name"]


if __name__ == "__main__":
    out, chk, full_lines = [], [], {}
    for s in SEASONS:
        d = load_pa(s)
        out.append(halves(d))
        full = full_lines[s] = line(d)
        sv = pd.read_csv(ROOT / "data" / f"savant_{s}.csv").set_index("player_id")
        j = sv.join(full.rename(columns={"pa": "pa_ours", "woba": "woba_ours"}).drop(columns="bb"), how="left")
        j = j[j.pa >= 300]
        chk.append(dict(season=s, games=d.game_pk.nunique(), pa=len(d), hitters=len(j),
                        missing=int(j.pa_ours.isna().sum()), pa_gap_max=int((j.pa - j.pa_ours).abs().max()),
                        r_woba=j.woba.corr(j.woba_ours), r_xwoba=j.est_woba.corr(j.xwoba),
                        gap_woba=(j.woba_ours - j.woba).mean(), gap_xwoba=(j.xwoba - j.est_woba).mean(),
                        untracked=d.untracked.sum() / d.bip.sum()))
    t = pd.concat(out, ignore_index=True)
    t.insert(1, "name", t["batter"].map(names()))
    # last season's full-year line, for hitters with 200+ PA in it (none for 2015 or 2021)
    prev = pd.concat([f[f.pa >= 200][["xwoba"]].assign(
        season=s + 1, c_prev_xwoba=lambda x: x.xwoba - x.xwoba.mean()).reset_index()
        for s, f in full_lines.items()])
    t = t.merge(prev[["batter", "season", "c_prev_xwoba"]], on=["batter", "season"], how="left")
    t.to_csv(ROOT / "data" / "halves.csv", index=False)
    c = pd.DataFrame(chk).round(4)
    c.to_csv(ROOT / "output" / "data_check.csv", index=False)
    print(c.to_string(index=False))
