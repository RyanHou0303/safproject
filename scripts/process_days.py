#!/usr/bin/env python3
"""Replay instrument-days once and write the model inputs that need the replay.

One pass per day feeds four consumers:
  * ``analyze_steps``          the Poisson pipeline's quality checks, observation
                               mask, all-level counts and per-second counts;
  * ``GridTap``                1-second quote grid, next-move labels, best-quote
                               flows and placement distances;
  * ``QueueStateAccumulator``  queue-reactive state exposure and best-quote counts;
  * ``EventLogger``            event-level log for Hawkes fitting.

A day fails unless the three agree: state exposure and logged valid intervals
equal the pipeline's valid exposure, logged six-stream counts equal the
pipeline's counts, and logged best-quote counts equal the queue-reactive counts.

Outputs, per day, under <out-root>/<SYMBOL>_<date>/ (everything the analysis notebook reads);
<out-root> defaults to data/processed/<symbol>_30d and the session manifest to the symbol's
data/metadata/databento/<SYMBOL>_MBO_*/sessions.csv:
  summary.json         pipeline summary (coverage, counts, quote statistics) plus grid
                       and placement totals
  time_bins.json       per-bin counts, valid seconds, rates and Fano factors
  seconds.npz          all_counts[s, 6] (all levels), top_counts[s, 6] (at the best),
                       exposure_ns[s]
  grid.npz             quote, valid, y_up, delay_s, censored, start_ns (see saf.data.day_grid)
  placement.npz        dist, side, replace, sec for every eligible addition
  queue_reactive.npz   exposure_ns[bins, spread, bid, ask], counts[..., stream],
                       size_sum, event_count, size_edges, streams, spread_labels
  events.parquet       one row per eligible event (see saf.data.event_log)
  events_meta.json     column/stream codes, window, valid intervals, totals
  process_summary.json window, totals, and the cross-checks

Run from the repository root:
    .venv/bin/python scripts/process_days.py --symbol SPY --all --jobs 6
    .venv/bin/python scripts/process_days.py --symbol SPY 2026-10-27 2026-10-28
    .venv/bin/python scripts/process_days.py --symbol NVDA --all --jobs 10 --skip-existing
"""

from __future__ import annotations

import argparse
import csv
import json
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

from replay_poisson_day import analyze_steps, resolve_session  # noqa: E402
from saf.config import load_config  # noqa: E402
from saf.data.binning import _to_ns  # noqa: E402
from saf.data.day_grid import GridTap  # noqa: E402
from saf.data.event_log import EventLogger  # noqa: E402
from saf.data.ingest import iter_mbo  # noqa: E402
from saf.data.queue_state import QR_STREAMS, QueueStateAccumulator  # noqa: E402
from saf.data.replay import replay_records  # noqa: E402

def default_out_root(symbol: str) -> Path:
    """Per-symbol processed-data folder, e.g. data/processed/nvda_30d/NVDA_<date>/."""
    return ROOT / "data/processed" / f"{symbol.lower()}_30d"


def default_sessions(symbol: str) -> Path:
    """The symbol's delivery manifest: data/metadata/databento/<SYMBOL>_MBO_*/sessions.csv."""
    found = sorted((ROOT / "data/metadata/databento").glob(f"{symbol}_MBO_*/sessions.csv"))
    if len(found) != 1:
        raise SystemExit(f"Expected one sessions.csv for {symbol}, found {len(found)}; pass --sessions.")
    return found[0]


def run_day(symbol: str, date: str, sessions: Path, out_root: Path, bin_minutes: int) -> str:
    config = load_config(ROOT / "configs/project.yaml")
    args = SimpleNamespace(date=date, symbol=symbol, sessions=sessions, start=None, end=None)
    start, end = resolve_session(args, config)
    path = ROOT / "data/raw" / config["data"]["dataset"] / symbol / f"xnas-itch-{date.replace('-', '')}.mbo.dbn.zst"
    out = out_root / f"{symbol}_{date}"
    out.mkdir(parents=True, exist_ok=True)

    t0 = monotonic()
    acc = QueueStateAccumulator(_to_ns(start), _to_ns(end), bin_seconds=bin_minutes * 60)
    tmp = out / "events.parquet.partial"
    log = EventLogger(tmp, _to_ns(start), _to_ns(end))
    grid = GridTap(_to_ns(start), _to_ns(end))
    with closing(iter_mbo(path)) as records, closing(replay_records(records)) as steps:
        result = analyze_steps(log.tap(acc.tap(grid.tap(steps))), start=start, end=end, bin_minutes=bin_minutes)
    acc.finish()
    log.finish()
    grid.finish()

    def check(ok, what):
        if not ok:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"{symbol} {date}: {what}")

    state_seconds = acc.exposure_ns.sum() / 1e9
    pipeline_seconds = result.summary["valid_exposure_seconds"]
    meta = log.meta()
    check(abs(state_seconds - pipeline_seconds) < 1e-6, f"state exposure {state_seconds} s != pipeline {pipeline_seconds} s")
    check(abs(meta["valid_seconds"] - pipeline_seconds) < 1e-6, f"logged valid {meta['valid_seconds']} s != pipeline {pipeline_seconds} s")
    check(meta["stream_counts"] == result.summary["counts"], "logged six-stream counts != pipeline counts")
    check(list(meta["qr_stream_counts"].values()) == acc.event_count.tolist(), "logged best-quote counts != queue-reactive counts")

    check(grid.top.sum() == acc.event_count.sum(), "grid best-quote counts != queue-reactive counts")

    g = grid.arrays()
    elapsed = monotonic() - t0
    day_summary = dict(result.summary)
    day_summary.update(
        symbol=symbol, trading_date=date, input_file=str(path), elapsed_seconds=elapsed,
        placement_offgrid_adds=grid.offgrid_adds, grid_valid_fraction=float(grid.grid_valid.mean()),
        grid_labelled_fraction=float((~g["grid"]["censored"]).mean()), mid_changes=grid.mid_changes)
    (out / "summary.json").write_text(json.dumps(day_summary, indent=2) + "\n")
    (out / "time_bins.json").write_text(json.dumps(result.bins, indent=2) + "\n")
    np.savez_compressed(out / "seconds.npz", all_counts=result.second_counts, top_counts=g["top_counts"],
                        exposure_ns=result.second_exposure_ns)
    np.savez_compressed(out / "grid.npz", **g["grid"])
    np.savez_compressed(out / "placement.npz", **g["placement"])
    np.savez_compressed(out / "queue_reactive.npz", **acc.arrays())
    tmp.replace(out / "events.parquet")
    meta.update(symbol=symbol, trading_date=date)
    (out / "events_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    summary = dict(
        symbol=symbol, trading_date=date, input_file=str(path),
        analysis_start=start.isoformat(), analysis_end=end.isoformat(), bin_minutes=bin_minutes,
        state_exposure_seconds=state_seconds, pipeline_valid_exposure_seconds=pipeline_seconds,
        counts_at_best=dict(zip(QR_STREAMS, map(int, acc.event_count))),
        avg_event_shares=dict(zip(QR_STREAMS, (acc.size_sum / np.maximum(acc.event_count, 1)).round(2).tolist())),
        pipeline_counts_all_levels=result.summary["counts"],
        event_rows=meta["rows"], event_groups=meta["groups"],
        events_parquet_mb=(out / "events.parquet").stat().st_size / 1e6,
        elapsed_seconds=monotonic() - t0,
    )
    (out / "process_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return f"{symbol} {date}: {summary['elapsed_seconds']:.0f}s, exposure {state_seconds:,.0f}s, " \
           f"events {meta['rows']:,} ({summary['events_parquet_mb']:.0f} MB), best-quote {int(acc.event_count.sum()):,}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dates", nargs="*", help="Trading dates, YYYY-MM-DD")
    p.add_argument("--all", action="store_true", help="Every date for the symbol in the sessions file")
    p.add_argument("--symbol", default="SPY")
    p.add_argument("--sessions", type=Path, help="Default: the symbol's data/metadata/databento/<SYMBOL>_MBO_*/sessions.csv")
    p.add_argument("--out-root", type=Path, help="Default: data/processed/<symbol>_30d")
    p.add_argument("--bin-minutes", type=int, default=15)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()
    args.sessions = args.sessions or default_sessions(args.symbol)
    args.out_root = args.out_root or default_out_root(args.symbol)

    dates = list(args.dates)
    if args.all:
        with args.sessions.open(newline="") as fh:
            dates += [r["trading_date"] for r in csv.DictReader(fh) if r["symbol"] == args.symbol]
    if not dates:
        p.error("Give dates or --all.")
    if args.skip_existing:
        dates = [d for d in dates if not (args.out_root / f"{args.symbol}_{d}" / "process_summary.json").exists()]
    # Largest files first so the long days do not finish last.
    raw = ROOT / "data/raw/XNAS.ITCH" / args.symbol
    dates.sort(key=lambda d: -(raw / f"xnas-itch-{d.replace('-', '')}.mbo.dbn.zst").stat().st_size)

    failed = []
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futs = {pool.submit(run_day, args.symbol, d, args.sessions, args.out_root, args.bin_minutes): d
                for d in dates}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception as exc:  # report every failed day, then exit non-zero
                failed.append(futs[f])
                print(f"FAILED {args.symbol} {futs[f]}: {exc!r}", flush=True)
    if failed:
        sys.exit(f"{len(failed)} day(s) failed: {sorted(failed)}")


if __name__ == "__main__":
    main()
