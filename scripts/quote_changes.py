#!/usr/bin/env python3
"""Replay instrument-days and write quote_changes.npz (every best bid/ask price change).

Adds one file to each existing processed day folder and leaves the other outputs untouched.
A day fails unless the next-move labels rebuilt from the recorded changes equal grid.npz exactly.

    .venv/bin/python scripts/quote_changes.py --symbol SPY --all --jobs 6
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from process_days import default_out_root, default_sessions  # noqa: E402
from replay_poisson_day import resolve_session  # noqa: E402
from saf.config import load_config  # noqa: E402
from saf.data.binning import _to_ns  # noqa: E402
from saf.data.ingest import iter_mbo  # noqa: E402
from saf.data.quote_changes import QuoteChangeTap, labels_from_changes  # noqa: E402
from saf.data.replay import replay_records  # noqa: E402


def run_day(symbol: str, date: str, sessions: Path, out_root: Path) -> str:
    config = load_config(ROOT / "configs/project.yaml")
    start, end = resolve_session(SimpleNamespace(date=date, symbol=symbol, sessions=sessions, start=None, end=None), config)
    path = ROOT / "data/raw" / config["data"]["dataset"] / symbol / f"xnas-itch-{date.replace('-', '')}.mbo.dbn.zst"
    out = out_root / f"{symbol}_{date}"
    g = np.load(out / "grid.npz")
    t0 = monotonic()
    tap = QuoteChangeTap(_to_ns(start), _to_ns(end))
    assert int(g["start_ns"]) == tap.start_ns, "window differs from grid.npz"
    with closing(iter_mbo(path)) as records, closing(replay_records(records)) as steps:
        for _ in tap.tap(steps):
            pass
    arr = tap.arrays()
    y, delay, censored = labels_from_changes(arr, g["quote"], g["valid"])
    if not (np.array_equal(y, g["y_up"]) and np.array_equal(censored, g["censored"])
            and np.allclose(delay, g["delay_s"], equal_nan=True)):
        bad = int((y != g["y_up"]).sum())
        raise ValueError(f"{symbol} {date}: labels rebuilt from quote changes differ from grid.npz ({bad} points)")
    np.savez_compressed(out / "quote_changes.npz", **arr)
    return f"{symbol} {date}: {len(arr['t_ns']):,} quote changes, labels match, {monotonic() - t0:.0f}s"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dates", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--symbol", default="SPY")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()
    sessions, out_root = default_sessions(args.symbol), default_out_root(args.symbol)
    dates = list(args.dates)
    if args.all:
        with sessions.open(newline="") as fh:
            dates += [r["trading_date"] for r in csv.DictReader(fh) if r["symbol"] == args.symbol]
    dates = [d for d in dates if (out_root / f"{args.symbol}_{d}" / "grid.npz").exists()]
    if args.skip_existing:
        dates = [d for d in dates if not (out_root / f"{args.symbol}_{d}" / "quote_changes.npz").exists()]
    raw = ROOT / "data/raw/XNAS.ITCH" / args.symbol
    dates.sort(key=lambda d: -(raw / f"xnas-itch-{d.replace('-', '')}.mbo.dbn.zst").stat().st_size)
    failed = []
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(run_day, args.symbol, d, sessions, out_root): d for d in dates}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception as exc:
                failed.append(futs[f])
                print(f"FAILED {args.symbol} {futs[f]}: {exc!r}", flush=True)
    if failed:
        sys.exit(f"{len(failed)} day(s) failed: {sorted(failed)}")


if __name__ == "__main__":
    main()
