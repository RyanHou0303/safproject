#!/usr/bin/env python3
"""Replay one instrument-day, fit six Poisson rates, and summarize share flows.

Run from the repository root:
    .venv/bin/python scripts/replay_poisson_day.py --date 2026-10-27
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, time, timedelta
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Matplotlib's default cache can be outside the writable project directory.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "saf-matplotlib"))

import numpy as np
import databento as db

from saf.config import load_config
from saf.data.binning import _to_ns, bin_event_stream
from saf.data.ingest import iter_mbo
from saf.data.replay import ReplayStep, replay_records
from saf.models.poisson import STREAMS, fit_poisson

SECOND = 1_000_000_000
STREAM_INDEX = {stream: i for i, stream in enumerate(STREAMS)}


@dataclass
class DayAnalysis:
    summary: dict
    bins: list[dict]
    second_counts: np.ndarray
    second_exposure_ns: np.ndarray
    second_shares: np.ndarray


def share_statistics(counts: dict[str, int], shares: dict[str, int], seconds: float) -> dict:
    """Descriptive quantity statistics; shares/second is not a Poisson intensity.

    Event marks are accumulated once from Event.record.size. In particular,
    an execution's linked cancellation does not add a second share quantity.
    Empty streams have an undefined mean event size, not a zero-sized event.
    """
    return {
        "shares": shares,
        "shares_per_second": {
            stream: shares[stream] / seconds if seconds > 0 else None
            for stream in STREAMS
        },
        "mean_event_size_shares": {
            stream: shares[stream] / counts[stream] if counts[stream] else None
            for stream in STREAMS
        },
    }


def valid_quote(quote: dict[str, int] | None) -> bool:
    """Observation mask: positive depth, finite prices, strictly positive spread."""
    return bool(
        quote is not None
        and 0 < quote["bid_price"] < quote["ask_price"] < 2**63 - 1
        and quote["bid_size"] > 0
        and quote["ask_size"] > 0
    )


def add_exposure(exposure: np.ndarray, left: int, right: int, start: int) -> None:
    """Accumulate one valid interval, clipped to the observation window."""
    left = max(left, start) - start
    right = min(right, start + len(exposure) * SECOND) - start
    if left >= right:
        return
    first = left // SECOND
    last = (right - 1) // SECOND
    if first == last:
        exposure[first] += right - left
    else:
        exposure[first] += (first + 1) * SECOND - left
        exposure[first + 1:last] += SECOND
        exposure[last] += right - last * SECOND


def analyze_steps(
    steps: Iterable[ReplayStep],
    *,
    start: datetime,
    end: datetime,
    bin_minutes: int = 15,
    progress_every: int = 0,
) -> DayAnalysis:
    """Stream replay steps into counts and valid exposure without retaining orders.

    Replay itself retains the live book. Counts include all price levels and
    both replacement legs, with one count per classified arrival. Share
    quantities are accumulated separately from each arrival's size mark.
    A group's arrivals are eligible only with a valid pre-group quote and no
    snapshot/reset. Exposure uses the post-group quote until the next group.
    All groups share their pre-group observation mask; intermediate quotes
    inside an F_LAST group are not treated as separate valid observations.
    Fail on source mixing, regressing receive times, or incremental quality
    flags (bad book/bad receive timestamp). A pre-window clear-book marker
    may have a synthetic/bad receive timestamp; it still clears the book.
    Never sort or silently skip reconstruction errors.
    """
    names = list(bin_event_stream([], start=start, end=end, bin_minutes=bin_minutes))
    start_ns, end_ns = _to_ns(start), _to_ns(end)
    if start_ns % SECOND or end_ns % SECOND:
        raise ValueError("Session boundaries must fall on whole seconds.")
    n_seconds = (end_ns - start_ns) // SECOND
    counts = np.zeros((n_seconds, len(STREAMS)), dtype=np.int64)
    shares = np.zeros_like(counts)
    exposure = np.zeros(n_seconds, dtype=np.int64)
    source = None
    first_ts = previous_ts = None
    run_start = None
    groups = raw = eligible_groups = 0
    excluded = Counter()
    excluded_shares = Counter()
    started = monotonic()

    for step in steps:
        last = step.records[-1]
        key = (int(last.publisher_id), int(last.instrument_id), int(last.channel_id))
        if source is None:
            source = key
        elif key != source:
            raise ValueError("Pass one instrument/source/channel only.")
        timestamp = int(last.ts_recv)
        if previous_ts is not None and timestamp < previous_ts:
            raise ValueError(f"Regressing ts_recv at sequence {last.sequence}.")
        if first_ts is None:
            first_ts = timestamp

        snapshot = any(int(record.flags) & 32 for record in step.records)
        reset = any(str(record.action) == "R" for record in step.records)
        for record in step.records:
            flags = int(record.flags)
            pre_window_clear = str(record.action) == "R" and int(record.ts_recv) < start_ns
            if not flags & 32 and (flags & 4 or (flags & 8 and not pre_window_clear)):
                raise ValueError(f"Bad-book or bad-ts_recv flag at sequence {record.sequence}.")

        groups += 1
        raw += len(step.records)
        eligible = valid_quote(step.quote_before) and not snapshot and not reset
        for event in step.events:
            event_ts = int(event.record.ts_recv)
            if event_ts > timestamp or (previous_ts is not None and event_ts < previous_ts):
                raise ValueError("Event receive timestamp is outside its replay interval.")
            if start_ns <= event_ts < end_ns:
                if eligible:
                    row = (event_ts - start_ns) // SECOND
                    column = STREAM_INDEX[event.stream]
                    counts[row, column] += 1
                    shares[row, column] += int(event.record.size)
                else:
                    excluded[event.stream] += 1
                    excluded_shares[event.stream] += int(event.record.size)
        if eligible and start_ns <= timestamp < end_ns:
            eligible_groups += 1

        # Close valid runs only when the observation mask changes. This avoids
        # splitting millions of individual dwell intervals into second bins.
        after_valid = valid_quote(step.quote_after)
        if run_start is not None and (not after_valid or timestamp >= end_ns):
            add_exposure(exposure, run_start, timestamp, start_ns)
            run_start = None
        if after_valid and run_start is None and timestamp < end_ns:
            run_start = timestamp

        previous_ts = timestamp
        if progress_every and groups % progress_every == 0:
            print(f"Replayed {groups:,} groups / {raw:,} records "
                  f"({monotonic() - started:.1f}s)", flush=True)
        if timestamp >= end_ns:
            break

    if first_ts is None or first_ts > start_ns or previous_ts < end_ns:
        raise ValueError("Input must cover session start and reach session end; no tail extrapolation.")
    if np.any((counts.sum(axis=1) > 0) & (exposure == 0)):
        raise ValueError("Arrivals without positive exposure; inspect receive-time boundaries.")

    bin_seconds = bin_minutes * 60
    bin_counts = {}
    bin_exposure = {}
    for i, name in enumerate(names):
        left, right = i * bin_seconds, min((i + 1) * bin_seconds, n_seconds)
        bin_counts[name] = dict(zip(STREAMS, map(int, counts[left:right].sum(axis=0))))
        bin_exposure[name] = int(exposure[left:right].sum()) / SECOND
    fitted = fit_poisson(bin_counts, bin_exposure)
    total_counts = dict(zip(STREAMS, map(int, counts.sum(axis=0))))
    total_shares = dict(zip(STREAMS, map(int, shares.sum(axis=0))))
    seconds = int(exposure.sum()) / SECOND
    pooled = fit_poisson({"session": total_counts}, {"session": seconds})["session"]
    bins = []
    for i, (name, fit) in enumerate(fitted.items()):
        left, right = i * bin_seconds, min((i + 1) * bin_seconds, n_seconds)
        full = exposure[left:right] == SECOND
        samples = counts[left:right][full]
        means = samples.mean(axis=0) if len(samples) else np.zeros(len(STREAMS))
        variances = samples.var(axis=0, ddof=1) if len(samples) > 1 else None
        fano = {
            stream: float(variances[j] / means[j])
            if variances is not None and means[j] > 0 else None
            for j, stream in enumerate(STREAMS)
        }
        bins.append({
            "time_bin": name,
            "counts": fit.counts,
            "exposure_seconds": fit.exposure_seconds,
            "rates_per_second": fit.rates_per_second,
            "full_observed_seconds": int(full.sum()),
            "fano_1s_counts": fano,
            **share_statistics(
                fit.counts,
                dict(zip(STREAMS, map(int, shares[left:right].sum(axis=0)))),
                fit.exposure_seconds,
            ),
        })
    summary = {
        "analysis_start": start.isoformat(),
        "analysis_end": end.isoformat(),
        "clock": "ts_recv",
        "source": dict(zip(("publisher_id", "instrument_id", "channel_id"), source)),
        "event_selection": "All price levels; replacement cancel/add legs included; arrivals, not shares.",
        "observation_mask": "Positive bid/ask depth and prices; bid < ask. Arrivals use pre-F_LAST-group quote; exposure uses post-group quote. Snapshot/reset groups have no counted arrivals.",
        "quality_policy": "Fail on incremental bad-book/bad-ts_recv flags, receive-time regression, or reconstruction/classification errors. Pre-window clear-book markers may have synthetic/bad receive timestamps and still clear the book. No reordering or silent skipping.",
        "replayed_groups_including_warmup": groups,
        "raw_records_including_warmup": raw,
        "eligible_groups_in_window": eligible_groups,
        "window_seconds": n_seconds,
        "valid_exposure_seconds": seconds,
        "coverage_fraction": seconds / n_seconds,
        "excluded_arrivals": dict(excluded),
        "excluded_shares": dict(excluded_shares),
        "counts": total_counts,
        "constant_rates_per_second": pooled.rates_per_second,
        **share_statistics(total_counts, total_shares, seconds),
        "share_interpretation": "Cumulative classified share flow, not unique shares or current depth. Replacements contribute cancel and add legs. Execution shares come from F once; its linked C is not another cancellation. Shares/second is a descriptive flow rate, not a Poisson event intensity.",
        "bin_minutes": bin_minutes,
        "interpretation": "Same-day descriptive fits, not held-out forecasts. Overdispersion can reflect batching, varying intensity, or dependence; it does not establish Hawkes excitation.",
    }
    return DayAnalysis(summary, bins, counts, exposure, shares)


def plot_diagnostics(result: DayAnalysis, output: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import poisson

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 160})
    bin_seconds = result.summary["bin_minutes"] * 60
    xs = np.arange(len(result.bins))
    full = result.second_exposure_ns == SECOND
    colors = {"bid": "#147d92", "ask": "#d76b36"}

    def panel_figure(subtitle):
        fig, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
        fig.suptitle(f"{title}\n{subtitle}\nAll price levels | ts_recv | same-day descriptive fit", fontsize=13)
        return fig, axes.flat

    width = result.summary["bin_minutes"]
    fig, axes = panel_figure(f"{width}-minute Poisson rates vs constant session rate")
    for stream, ax in zip(STREAMS, axes):
        rates = [b["rates_per_second"][stream] if b["rates_per_second"] else np.nan
                 for b in result.bins]
        ax.plot(xs, rates, marker="o", ms=3, color=colors[stream.split("_")[0]],
                label="Count / valid seconds in bin")
        ax.axhline(result.summary["constant_rates_per_second"][stream],
                   color="#6b7280", ls="--", label="Constant session rate")
        ticks = xs[::max(1, len(xs) // 6)]
        ax.set_xticks(ticks, [result.bins[i]["time_bin"].split("-")[0][:5] for i in ticks])
        ax.set(title=stream, xlabel="America/New_York", ylabel="Arrivals / valid second")
        ax.grid(alpha=.15)
        ax.legend(fontsize=8)
    fig.savefig(output / "lambda_comparison.png")
    plt.close(fig)

    fig, axes = panel_figure("Observed 1-second counts vs fitted Poisson distributions")
    for j, (stream, ax) in enumerate(zip(STREAMS, axes)):
        samples = result.second_counts[full, j]
        if not len(samples):
            ax.set(title=stream)
            ax.text(.5, .5, "No fully observed seconds", ha="center", transform=ax.transAxes)
            continue
        cutoff = max(5, min(5000, int(np.ceil(np.quantile(samples, .995)))))
        k = np.arange(cutoff + 1)
        empirical = np.bincount(samples, minlength=cutoff + 1)[:cutoff + 1] / len(samples)
        constant = result.summary["constant_rates_per_second"][stream]
        mixture = np.zeros(len(k))
        for i, b in enumerate(result.bins):
            lo, hi = i * bin_seconds, (i + 1) * bin_seconds
            observed = full[lo:hi]
            if observed.any():
                # Match the theoretical fit to exactly these fully observed
                # seconds, including observed zero-count seconds.
                rate = result.second_counts[lo:hi, j][observed].mean()
                mixture += observed.sum() / len(samples) * poisson.pmf(k, rate)
        ax.step(k, empirical, where="mid", color=colors[stream.split("_")[0]], label="Observed")
        ax.plot(k, poisson.pmf(k, constant), color="#6b7280", ls="--", label="Constant Poisson")
        ax.plot(k, mixture, color="#7546a0", label=f"{width}-minute Poisson mixture")
        ax.set(title=stream, xlabel="Arrivals in a fully observed second", ylabel="Probability")
        ax.text(.98, .95, f"Observed tail beyond axis: {(samples > cutoff).mean():.2%}",
                ha="right", va="top", transform=ax.transAxes, fontsize=8)
        ax.legend(fontsize=8)
        ax.grid(alpha=.15)
    fig.savefig(output / "count_distribution.png")
    plt.close(fig)

    fig, axes = panel_figure("Within-bin dispersion of 1-second counts (variance / mean)")
    for stream, ax in zip(STREAMS, axes):
        values = [b["fano_1s_counts"][stream] for b in result.bins]
        ax.bar(xs, [v if v is not None else np.nan for v in values],
               color=colors[stream.split("_")[0]], alpha=.8)
        ax.axhline(1, color="#6b7280", ls="--", label="Poisson reference = 1")
        ticks = xs[::max(1, len(xs) // 6)]
        ax.set_xticks(ticks, [result.bins[i]["time_bin"].split("-")[0][:5] for i in ticks])
        ax.set(title=stream, xlabel="America/New_York", ylabel="Fano factor")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=.15)
    fig.savefig(output / "dispersion.png")
    plt.close(fig)

    fig, axes = panel_figure(f"{width}-minute share flows vs constant session share flows")
    for stream, ax in zip(STREAMS, axes):
        rates = [b["shares_per_second"][stream] if b["shares_per_second"][stream] is not None
                 else np.nan for b in result.bins]
        ax.plot(xs, rates, marker="o", ms=3, color=colors[stream.split("_")[0]],
                label="Share quantity / valid seconds in bin")
        ax.axhline(result.summary["shares_per_second"][stream],
                   color="#6b7280", ls="--", label="Constant session share flow")
        ticks = xs[::max(1, len(xs) // 6)]
        ax.set_xticks(ticks, [result.bins[i]["time_bin"].split("-")[0][:5] for i in ticks])
        ax.set(title=stream, xlabel="America/New_York", ylabel="Shares / valid second")
        ax.grid(alpha=.15)
        ax.legend(fontsize=8)
    fig.savefig(output / "share_flow_comparison.png")
    plt.close(fig)


def resolve_session(args, config: dict) -> tuple[datetime, datetime]:
    day = datetime.strptime(args.date, "%Y-%m-%d").date()
    session = None
    if args.sessions:
        manifests = [args.sessions]
    elif config["data"].get("date_manifest"):
        manifests = [config["data"]["date_manifest"]]
    else:
        manifests = sorted((ROOT / "data/metadata/databento").glob("*/sessions.csv"))
    for manifest in manifests:
        with Path(manifest).open(newline="") as handle:
            matches = [row for row in csv.DictReader(handle)
                       if row["symbol"] == args.symbol and row["trading_date"] == args.date]
        for row in matches:
            if session is not None and row != session:
                raise ValueError("Conflicting session manifests; specify --sessions.")
            session = row
    if manifests and session is None:
        raise ValueError("Date/symbol absent from session manifest (possibly a non-trading day).")
    zone = ZoneInfo(session["timezone"] if session else config["session"]["timezone"])
    left = args.start or (session["analysis_start"] if session else config["session"]["analysis_start"])
    right = args.end or (session["analysis_end"] if session else config["session"]["analysis_end"])
    start = datetime.combine(day, time.fromisoformat(left), zone)
    end = datetime.combine(day, time.fromisoformat(right), zone)
    if session:
        start = max(start, datetime.combine(day, time.fromisoformat(session["market_open"]), zone))
        end = min(end, datetime.combine(day, time.fromisoformat(session["market_close"]), zone))
    return start, end


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="2026-10-27", help="Local trading date, YYYY-MM-DD")
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--input", type=Path, help="Override automatic local DBN discovery")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/project.yaml")
    parser.add_argument("--sessions", type=Path, help="Session CSV, including early-close hours")
    parser.add_argument("--start", help="Override analysis start, HH:MM:SS")
    parser.add_argument("--end", help="Override analysis end, HH:MM:SS")
    parser.add_argument("--bin-minutes", type=int, default=15)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    start, end = resolve_session(args, config)
    # Validate arguments before opening/replaying a potentially large file.
    bin_event_stream([], start=start, end=end, bin_minutes=args.bin_minutes)
    if args.input:
        path = args.input.resolve()
    else:
        directory = config["paths"]["raw_dir"] / config["data"]["dataset"] / args.symbol
        matches = sorted(directory.rglob(f"*{args.date.replace('-', '')}.mbo.dbn*"))
        if len(matches) != 1:
            parser.error(f"Expected one DBN file, found {len(matches)}; specify --input.")
        path = matches[0]
    metadata = db.DBNStore.from_file(path)
    try:
        if metadata.dataset != config["data"]["dataset"] or metadata.schema != db.Schema.MBO:
            parser.error("Input dataset/schema does not match the configured MBO source.")
        if args.symbol not in metadata.symbols:
            parser.error(f"Requested symbol {args.symbol} is absent from input metadata.")
    finally:
        metadata.reader.close()
    output = args.output_dir or config["paths"]["artifacts_dir"] / "poisson" / f"{args.symbol}_{args.date}"
    print(f"Input: {path}\nWindow: {start.isoformat()} to {end.isoformat()}\n"
          "Replaying from file start for book initialization...", flush=True)
    started = monotonic()
    with closing(iter_mbo(path)) as records, closing(replay_records(records)) as steps:
        result = analyze_steps(steps, start=start, end=end, bin_minutes=args.bin_minutes,
                               progress_every=1_000_000)
    result.summary.update({"symbol": args.symbol, "input_file": str(path.resolve()),
                           "elapsed_replay_seconds": monotonic() - started})
    output.mkdir(parents=True, exist_ok=True)
    plot_diagnostics(result, output, f"{args.symbol} | {args.date}")
    (output / "summary.json").write_text(json.dumps(result.summary, indent=2) + "\n")
    (output / "time_bins.json").write_text(json.dumps(result.bins, indent=2) + "\n")
    np.savez_compressed(output / "one_second_counts.npz", counts=result.second_counts,
                        shares=result.second_shares,
                        exposure_ns=result.second_exposure_ns,
                        streams=np.array(STREAMS), start_ns=_to_ns(start))
    print(json.dumps({"output_dir": str(output.resolve()),
                      "coverage_fraction": result.summary["coverage_fraction"],
                      "counts": result.summary["counts"],
                      "lambda_per_second": result.summary["constant_rates_per_second"],
                      "shares": result.summary["shares"],
                      "shares_per_second": result.summary["shares_per_second"],
                      "mean_event_size_shares": result.summary["mean_event_size_shares"]}, indent=2))


if __name__ == "__main__":
    main()
