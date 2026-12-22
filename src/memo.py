"""Build the chart and the two-page memo. Every result in the text comes from output/*.json or *.csv."""
import json, shutil, subprocess, tempfile, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
J = {k: json.loads((OUT / f"{k}.json").read_text()) for k in ["build_results", "test_results", "robustness", "context"]}
B, T, R, C = J["build_results"], J["test_results"], J["robustness"], J["context"]
BLUE, ORANGE, INK, MUTE, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
r2 = lambda v: f"{abs(v) if abs(v) < .005 else v:.2f}".replace("0.", ".")
r3 = lambda v: f"{v:.3f}".replace("0.", ".")
pts = lambda v: f"{v*1000:.1f}"


def chart():
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9.5, "svg.fonttype": "path"})
    by = {int(k): v for k, v in B["by_season"].items()} | {2026: T["r"]}
    fig, ax = plt.subplots(figsize=(7.1, 2.45))
    for a, b, lab in [(2014.6, 2017.5, "Seasons in the 2018 study"), (2025.5, 2026.5, "Held-out\ntest")]:
        ax.axvspan(a, b, color="#f3f3f3", lw=0, zorder=0)
        ax.text((a + b) / 2, .585, lab, ha="center", va="top", color=MUTE, fontsize=8.5, linespacing=1.1)
    for s, v in by.items():
        if v["xwoba"] - v["woba"] >= .025:
            ax.plot([s, s], [v["woba"], v["xwoba"]], color="#bdbdbd", lw=2, zorder=1)
    xs = list(by)
    # when the two values nearly touch, set them side by side so both can be seen
    dx = [.13 if by[s]["xwoba"] - by[s]["woba"] < .025 else 0 for s in xs]
    ax.scatter([x - o for x, o in zip(xs, dx)], [by[s]["xwoba"] for s in xs], s=62, color=BLUE, zorder=3, edgecolor="white", lw=1.2, label="Expected wOBA")
    ax.scatter([x + o for x, o in zip(xs, dx)], [by[s]["woba"] for s in xs], s=62, color=ORANGE, marker="D", zorder=2, edgecolor="white", lw=1.2, label="wOBA")
    for s in (2015, 2021, 2026):
        ax.annotate(r2(by[s]["xwoba"]), (s, by[s]["xwoba"]), (0, 7), textcoords="offset points", ha="center", color=INK, fontsize=8.5)
        ax.annotate(r2(by[s]["woba"]), (s, by[s]["woba"]), (0, -15), textcoords="offset points", ha="center", color=INK, fontsize=8.5)
    ax.text(2020, .02, "2020 left out\n(season began\nin late July)", ha="center", va="bottom", color=MUTE, fontsize=8)
    ax.set(xlim=(2014.6, 2026.5), ylim=(0, .6), xticks=[s for s in range(2015, 2027) if s != 2020], yticks=[0, .1, .2, .3, .4, .5])
    ax.set_yticklabels(["0", ".1", ".2", ".3", ".4", ".5"])
    ax.set_ylabel("Correlation with\nsecond-half wOBA", color=MUTE)
    ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTE)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.legend(loc="lower left", ncol=2, frameon=False, bbox_to_anchor=(0, -.02), handletextpad=.2, columnspacing=1.2)
    fig.tight_layout(pad=.3)
    fig.savefig(OUT / "chart.svg"); fig.savefig(OUT / "chart.png", dpi=200)


def rows():
    a, b = B["cv"], T["models"]
    allr = B["replication"]["2015-2025"]["r"]
    single = {"Expected wOBA": ("xwOBA", "xwoba"), "wOBA": ("wOBA", "woba"), "Walk rate": ("Walk rate", "bb"), "Strikeout rate": ("Strikeout rate", "k")}
    out = [f"<tr><td>{n}</td><td>{r2(allr[s])}</td><td>{pts(a[m]['rmse'])}</td><td>{r2(T['r'][s])}</td><td>{pts(b[m]['rmse'])}</td></tr>"
           for n, (m, s) in single.items()]
    for n, m in {"Expected wOBA + walks + strikeouts": "xwOBA + K + BB", "All four together": "wOBA + xwOBA + K + BB",
                 "No stats: guess league average": "No stats (league average)"}.items():
        out.append(f"<tr><td>{n}</td><td></td><td>{pts(a[m]['rmse'])}</td><td></td><td>{pts(b[m]['rmse'])}</td></tr>")
    return "".join(out)


def players():
    f = pd.read_csv(OUT / "flagged_2026.csv").merge(
        pd.read_csv(OUT / "test_2026_predictions.csv")[["name", "pred_woba", "pred_xwoba"]], on="name", validate="1:1")
    f["win"] = (f.woba_2 - f.pred_xwoba).abs() < (f.woba_2 - f.pred_woba).abs()
    out = ""
    for i, p in f.iterrows():
        if i in (0, 5):
            out += f"<tr class='sub'><td colspan='5'>{'Looked better than the contact' if i == 0 else 'Looked worse than the contact'}</td></tr>"
        out += (f"<tr><td>{p['name']}</td><td>{r3(p.woba_1)}</td><td>{r3(p.xwoba_1)}</td><td>{r3(p.woba_2)}</td>"
                f"<td>{'Expected wOBA' if p.win else 'wOBA'}</td></tr>")
    return out, int(f.win.sum()), f.set_index("name")


def html():
    rep, old, new = B["replication"]["2015-2017"], B["replication"]["2015-2025"], B["replication"]["2018-2025"]
    pr, prt = R["prior season"]["models"], T["prior"]
    prw, pro = pr["xwOBA + last year's xwOBA"], pr["xwOBA"]
    good, bad = C["2015-2025 looked too good"], C["2015-2025 looked too bad"]
    g26, b26 = C["2026 looked too good"], C["2026 looked too bad"]
    ptab, wins, P = players()
    p = lambda n, c: r3(P.loc[n, c])
    slope = json.loads((OUT / "locked_model.json").read_text())["models"]["xwOBA"]["coef"][1]
    dl = R["July 31 deadline, 150+ PA"]
    wins_all = sum(v["xwoba"] > v["woba"] for v in B["by_season"].values())
    h = pd.read_csv(ROOT / "data" / "halves.csv").assign(g1=lambda x: x.woba_1 - x.xwoba_1, g2=lambda x: x.woba_2 - x.xwoba_2)
    ar = h[(h.name == "Luis Arraez") & h.season.isin([2022, 2023, 2025, 2026])]
    se = h[(h.name == "Corey Seager") & h.season.isin([2022, 2024, 2025, 2026])]
    assert len(ar) == 4 and (ar.g1 > .020).all() and (ar.g2 <= 0).all()
    assert len(se) == 4 and (se.g1 <= -.040).all() and (se.woba_2 > se.woba_1).all()
    assert (b26["n"] - b26["declined"]) * 2 < b26["n"]
    assert wins_all == 10 and T["r"]["xwoba"] > T["r"]["woba"] and .45 < slope < .55
    assert T["x_minus_w"]["ci"][0] < 0 < T["x_minus_w"]["ci"][1] and prt["ci"][0] < 0 < prt["ci"][1] and prw["ci_vs_xwoba"][1] < 0
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Which first-half hitting stats to trust at the deadline</title>
<style>
@page {{ size: Letter; margin: .5in .72in }}
body {{ font: 9.6pt/1.36 "Segoe UI", Arial, sans-serif; color: {INK}; margin: 0 }}
h1 {{ font-size: 17pt; line-height: 1.15; margin: 0 0 5pt }}
h2 {{ font-size: 11.5pt; margin: 9pt 0 2pt; break-after: avoid }}
p {{ margin: 0 0 5pt }} .lead {{ font-size: 10.4pt }}
figure {{ margin: 8pt 0 6pt; break-inside: avoid }} figure img {{ width: 100% }}
.cap {{ font-weight: 600; margin: 0 0 3pt }} .note {{ color: {MUTE}; font-size: 8.6pt; line-height: 1.35 }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.9pt; margin: 2pt 0 4pt; font-variant-numeric: tabular-nums; break-inside: avoid }}
th {{ text-align: right; font-weight: 600; color: {MUTE}; border-bottom: 1px solid #999; padding: 2pt 6pt; vertical-align: bottom }}
td {{ text-align: right; padding: 1.2pt 6pt; border-bottom: 1px solid {GRID} }}
th:first-child, td:first-child {{ text-align: left; padding-left: 0 }}
.sub td {{ color: {MUTE}; font-weight: 600; padding-top: 4pt }}
ol {{ margin: 0 0 6pt; padding-left: 16pt }} li {{ margin-bottom: 3pt }} a {{ color: {INK} }}
</style>
<h1>At the trade deadline, trust expected wOBA over wOBA, and don't trust either too much</h1>
<p class="lead">wOBA measures a hitter's overall results. Expected wOBA swaps the result of each ball in play for what that quality of contact usually produces. In all 11 seasons I checked, a hitter's first-half expected wOBA predicted his second-half wOBA better than his first-half wOBA did. Adding wOBA, strikeout rate and walk rate gave no gain I could measure. The edge was smaller in 2026, the season I held back as a test.</p>

<h2>Does the 2018 finding still hold?</h2>
<p>Yes. Alex Chamberlain's <a href="https://fantasy.fangraphs.com/the-in-season-predictiveness-of-xwoba">2018 FanGraphs study</a> covered 2015 to 2017 and found that first-half expected wOBA had a .41 correlation with second-half wOBA, against .33 for wOBA itself. My rebuild of those seasons gives {r2(rep['r']['xwoba'])} and {r2(rep['r']['woba'])}, from {rep['n']} hitter-seasons to his 499. From 2018 to 2025 the figures are {r2(new['r']['xwoba'])} and {r2(new['r']['woba'])}.</p>
<figure><p class="cap">Expected wOBA was the better predictor every season, but 2026 was its weakest</p><img src="chart.svg" alt="Correlation of first-half wOBA and expected wOBA with second-half wOBA, by season, 2015 to 2026">
<p class="note">Hitters with 200+ plate appearances both through June 30 and from July 1. A correlation of 0 means no relationship and 1 means a perfect one.</p></figure>

<h2>Does combining stats do better?</h2>
<p>No. I built each forecast on 2015 to 2025 and fixed it before scoring 2026. "Typical miss" is how far the forecast landed from the hitter's real second-half wOBA, in points (10 points is .010).</p>
<table><tr><th>First-half stat used</th><th>Correlation,<br>2015–2025</th><th>Typical miss,<br>2015–2025</th><th>Correlation,<br>2026 test</th><th>Typical miss,<br>2026 test</th></tr>{rows()}</table>
<p class="note">Typical miss is root mean squared error. For 2015–2025, each season was forecast by a model built without it.</p>
<p>Walk rate carries some signal, but expected wOBA already counts walks. Strikeout rate alone says almost nothing about second-half wOBA, probably because many high-strikeout hitters also hit for power.</p>
<p>The 2026 test points the same way with less force. Expected wOBA had the higher correlation ({r2(T['r']['xwoba'])} to {r2(T['r']['woba'])}), but its typical miss was almost the same as wOBA's, and {T['n']} hitters are too few to rule out a tie. One season can't show whether that is bad luck or a real change.</p>

<h2 style='break-before: page; margin-top: 0'>Hitters whose first half looked misleading</h2>
<p>These are the five largest gaps in each direction in 2026, picked from first-half numbers only, so the misses are here too.</p>
<table><tr><th>2026 hitter</th><th>First-half<br>wOBA</th><th>First-half<br>expected wOBA</th><th>Second-half<br>wOBA</th><th>Closer<br>forecast</th></tr>{ptab}</table>
<p><b>Ernie Clement</b> is the clearest warning. His {p('Ernie Clement','woba_1')} looked about average, his contact said {p('Ernie Clement','xwoba_1')}, and he hit {p('Ernie Clement','woba_2')}. <b>Luis Arraez</b> beat his expected wOBA by more than 20 points in the first half of 2022, 2023, 2025 and 2026, and the surplus was gone in the second half each time. <b>Corey Seager</b> is the reverse: he trailed his by 40 or more in 2022, 2024, 2025 and 2026, and hit better in the second half all four times.</p>
<p><b>TJ Rumfield</b> and <b>Brandon Nimmo</b> show the limits. Rumfield kept hitting ({p('TJ Rumfield','woba_2')}) and Nimmo got worse ({p('Brandon Nimmo','woba_2')}) when the contact numbers said otherwise. Across these ten, the two forecasts split {wins}–{10-wins}.</p>
<p>The longer record is stronger. From 2015 to 2025, {good['n']} hitters beat their expected wOBA by 30 points or more in the first half. They averaged {r3(good['woba_1'])}, then {r3(good['woba_2'])}, and {good['declined']} of them declined. Another {bad['n']} trailed by 30 or more; they went from {r3(bad['woba_1'])} to {r3(bad['woba_2'])}, and {bad['n']-bad['declined']} improved. In 2026, {g26['declined']} of {g26['n']} in the first group declined, but only {b26['n']-b26['declined']} of {b26['n']} in the second improved.</p>

<h2>What I'd tell a general manager</h2>
<ol>
<li><b>Price hitters on expected wOBA, and count on half the edge.</b> If a hitter's first-half expected wOBA is 40 points above average, expect his second-half wOBA to be about 20 above.</li>
<li><b>Treat a 30-point gap as a reason to negotiate.</b> Don't pay full price for a hitter whose results are well ahead of his contact. Ask about the ones whose results are well behind, knowing that fewer than half of them improved in 2026.</li>
<li><b>Look at last season too.</b> It helped where the other first-half stats didn't. Weighting last year's expected wOBA equally with this year's first half cut the typical miss from {pts(pro['rmse'])} to {pts(prw['rmse'])} points in the older seasons. The 2026 gain was smaller ({pts(prt['rmse_xwoba'])} to {pts(prt['rmse_with_last'])}) and could be chance.</li>
<li><b>Use this to break ties, not to make the case.</b> The typical miss is close to 40 points, not much better than guessing league average for everyone. Even a perfect read of talent would reach a correlation of only about {r2(B['luck']['ceiling_r'])}, because half a season holds that much luck.</li>
</ol>

<h2>What this can't tell you</h2>
<p>Only hitters who kept their jobs for 200 plate appearances in each half are counted, so injuries and benchings are missing. Expected wOBA ignores speed on most batted balls and ignores the ballpark. I split at June 30 to match the study; splitting at the July 31 deadline (150+ plate appearances) gives the same order, {r2(dl['r']['xwoba'])} to {r2(dl['r']['woba'])}. I thought to test last season's numbers only after seeing the older data, though before scoring 2026.</p>
<p class="note">Data: MLB Statcast pitch-level records, pulled with pybaseball; 2020 left out. {B['n_train']:,} hitter-seasons for building, {T['n']} for testing. Study: Alex Chamberlain, "The In-Season Predictiveness of xwOBA," RotoGraphs, FanGraphs, September 5, 2018.</p>
</html>"""


if __name__ == "__main__":
    chart()
    page = OUT / "memo.html"
    page.write_text(html(), encoding="utf-8")
    exe = next(p for p in [shutil.which("msedge"), r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                           r"C:\Program Files\Google\Chrome\Application\chrome.exe"] if p and Path(p).exists())
    pdf = ROOT / "First-Half Hitting Stats Memo.pdf"
    # A throwaway profile, so an already-open browser does not swallow the print job.
    # Edge can return before the file is written, so remove the old one and wait for the new.
    pdf.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof:
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={prof}",
                        "--no-pdf-header-footer", f"--print-to-pdf={pdf}", page.as_uri()],
                       check=True, capture_output=True, timeout=60)
        for _ in range(100):
            if pdf.exists() and pdf.read_bytes().rstrip().endswith(b"%%EOF"):
                break
            time.sleep(.2)
    import pymupdf
    doc = pymupdf.open(pdf)
    print(pdf.name, len(doc), "pages")
    assert len(doc) <= 2, "memo runs past two pages"
