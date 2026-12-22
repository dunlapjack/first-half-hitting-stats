"""Pull pitch-level Statcast with pybaseball and keep one row per plate appearance.

Usage: python src/pull_data.py [season ...]     (cached seasons are skipped)

A day that still fails after retries stops that season from being cached, so a
partial season can never be mistaken for a complete one.
"""
import sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from pybaseball import statcast, statcast_batter_expected_stats

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
PA_DIR = ROOT / "data" / "pa"
SEASONS = [2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026]  # 2020 began July 23
COLS = ["game_pk", "game_date", "game_type", "at_bat_number", "batter", "events",
        "woba_value", "woba_denom", "estimated_woba_using_speedangle",
        "launch_speed", "launch_angle", "launch_speed_angle", "home_team"]
WORKERS = 10


def pull_day(day):
    for attempt in range(4):
        try:
            df = statcast(day, day, verbose=False, parallel=False)
            if df is None or df.empty:
                return None
            df = df[df["events"].notna() & (df["events"] != "") & (df["game_type"] == "R")]
            return df[COLS] if len(df) else None
        except Exception as exc:  # network or parse trouble: back off, then retry
            err = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{day}: {err}")


def main():
    PA_DIR.mkdir(parents=True, exist_ok=True)
    for season in [int(a) for a in sys.argv[1:]] or SEASONS:
        out = PA_DIR / f"pa_{season}.parquet"
        if not out.exists():
            t = time.time()
            days = [d.strftime("%Y-%m-%d") for d in pd.date_range(f"{season}-03-15", f"{season}-10-06")]
            with ThreadPoolExecutor(WORKERS) as ex:
                frames = [f for f in ex.map(pull_day, days) if f is not None]
            pa = pd.concat(frames, ignore_index=True).drop_duplicates(["game_pk", "at_bat_number"])
            pa["game_date"] = pd.to_datetime(pa["game_date"])
            pa.to_parquet(out, index=False)
            print(season, f"rows={len(pa):,} games={pa.game_pk.nunique()} {time.time()-t:.0f}s", flush=True)
        # Savant's own season totals: used for player names and as an outside check
        lb = ROOT / "data" / f"savant_{season}.csv"
        if not lb.exists():
            statcast_batter_expected_stats(season, minPA=100).to_csv(lb, index=False)


if __name__ == "__main__":
    main()
