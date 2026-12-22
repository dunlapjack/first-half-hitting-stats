"""Checks on simulated hitters with a known answer. Run: python src/test_analyze.py"""
import contextlib, io, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import analyze


def fake(seed=0, n=400):
    rng, rows = np.random.default_rng(seed), []
    for i, s in enumerate([2015, 2016, 2017, 2018, 2019, 2026]):
        talent = rng.normal(.320, .030, n)
        rows.append(pd.DataFrame(dict(
            batter=np.arange(n), name="x", season=s, xwoba_2=.3, c_prev_xwoba=rng.normal(0, .02, n), pa_1=rng.integers(150, 350, n), pa_2=rng.integers(150, 350, n),
            woba_1=talent + .01 * i + rng.normal(0, .035, n), xwoba_1=talent + .01 * i + rng.normal(0, .015, n),
            k_1=rng.normal(.22, .05, n), bb_1=rng.normal(.08, .02, n),          # pure noise here
            woba_2=talent + .01 * i + rng.normal(0, .03, n), noise_2=.03**2)))
    return pd.concat(rows, ignore_index=True)


def run(t, fn):
    with contextlib.redirect_stdout(io.StringIO()):
        fn(t)


with tempfile.TemporaryDirectory() as tmp:
    analyze.OUT, analyze.LOCK = Path(tmp), Path(tmp) / "lock.json"
    t = fake()
    try:
        run(t, analyze.test)
        raise AssertionError("test ran without a lock")
    except SystemExit:
        pass
    run(t, analyze.build)
    a = json.loads((Path(tmp) / "build_results.json").read_text())
    ma = json.loads(analyze.LOCK.read_text())["models"]
    # xwOBA is the cleaner reading of talent, so it must win, near its theoretical slope
    assert a["replication"]["2015-2025"]["x_minus_w"]["ci"][0] > 0
    assert abs(ma["xwOBA"]["coef"][1] - .030**2 / (.030**2 + .015**2)) < .06, ma["xwOBA"]
    assert abs(ma["K + BB"]["coef"][1]) < .05                     # noise gets no weight
    assert abs(a["luck"]["ceiling_r"] - np.sqrt(.5)) < .05
    # wrecking 2026 must not change anything the build step produces
    t2 = t.copy()
    t2.loc[t2.season == 2026, ["woba_1", "xwoba_1", "woba_2"]] = 9.9
    run(t2, analyze.build)
    assert json.loads((Path(tmp) / "build_results.json").read_text()) == a
    assert json.loads(analyze.LOCK.read_text())["models"] == ma
    run(t, analyze.test)
print("all checks passed")
