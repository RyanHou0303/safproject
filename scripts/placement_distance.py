#!/usr/bin/env python3
"""Plot new-order placement distances; no tail distribution is fitted.

    .venv/bin/python scripts/placement_distance.py --date 2026-10-27
"""

import argparse
from collections import Counter
from contextlib import closing
from decimal import Decimal
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import databento as db
import numpy as np

from scripts.replay_poisson_day import resolve_session, valid_quote
from saf.config import load_config
from saf.data.binning import _to_ns
from saf.data.ingest import iter_mbo
from saf.data.replay import replay_records


def collect_distances(steps, *, start, end, progress_every=0, weighting="events"):
    """Accumulate eligible adds by event count or added shares at each distance.

    Native-source references precede the entire message, including both C/A
    replacement legs. Snapshot adds are excluded by the existing classifier.
    Invalid references are excluded; skipped totals use the selected weight.
    """
    if weighting not in {"events", "shares"}:
        raise ValueError("weighting must be events or shares")
    start_ns, end_ns = _to_ns(start), _to_ns(end)
    if start_ns >= end_ns:
        raise ValueError("start must precede end")
    groups = {f"{side}_{kind}": Counter()
              for side in ("bid", "ask") for kind in ("add", "replacement")}
    skipped = Counter()
    source = first_ts = last_ts = None
    for index, step in enumerate(steps, 1):
        if progress_every and index % progress_every == 0:
            print(f"Replayed {index:,} completed groups", flush=True)
        record = step.records[-1]
        timestamp = int(record.ts_recv)
        key = (int(record.publisher_id), int(record.instrument_id), int(record.channel_id))
        if source is not None and source != key:
            raise ValueError("Pass one instrument/source/channel only")
        if last_ts is not None and timestamp < last_ts:
            raise ValueError("Regressing ts_recv; input is not reordered")
        source = key
        first_ts = timestamp if first_ts is None else first_ts
        last_ts = timestamp
        for raw in step.records:
            flags = int(raw.flags)
            early_clear = str(raw.action) == "R" and int(raw.ts_recv) < start_ns
            if not flags & 32 and (flags & 4 or (flags & 8 and not early_clear)):
                raise ValueError(f"Bad-book/bad-receive-time flag at sequence {raw.sequence}")
        if step.event_quotes_before is None:
            raise ValueError("Enable capture_event_quotes in replay_records")
        for event, quote in zip(step.events, step.event_quotes_before, strict=True):
            raw = event.record
            if not event.stream.endswith("_add") or not start_ns <= int(raw.ts_recv) < end_ns:
                continue
            side = event.stream.split("_")[0]
            name = f"{side}_{'replacement' if event.is_replace else 'add'}"
            weight = int(raw.size) if weighting == "shares" else 1
            if not valid_quote(quote):
                skipped[name] += weight
                continue
            difference = (quote["bid_price"] - int(raw.price) if side == "bid"
                          else int(raw.price) - quote["ask_price"])
            groups[name][difference] += weight
        if timestamp >= end_ns:
            break
    if first_ts is None or first_ts > start_ns or last_ts < end_ns:
        raise ValueError("Input must cover the complete analysis window")
    return groups, dict(skipped)


def plot_distances(groups, output, *, scale, unit, title, weighting="events"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    shares = weighting == "shares"
    noun = "added shares" if shares else "adds"
    fig.suptitle(f"{title} | Placement distance before each source message\n"
                 f"{'Share' if shares else 'Event'}-weighted added flow | ordinary and replacement adds separated")
    for row, kind in enumerate(("add", "replacement")):
        for side, color in (("bid", "#147d92"), ("ask", "#d76b36")):
            histogram = groups[f"{side}_{kind}"]
            if not histogram:
                continue
            raw = sorted(histogram)
            distances = np.array(raw, dtype=float) / scale
            counts = np.array([histogram[d] for d in raw], dtype=np.int64)
            cumulative = np.cumsum(counts)
            # Show the central 99% without pretending that omitted tails vanish.
            lo, hi = np.searchsorted(cumulative, [.005 * counts.sum(), .995 * counts.sum()])
            shown = slice(lo, hi + 1)
            mass = counts[shown].sum() / counts.sum()
            values = counts[shown] if shares else counts[shown] / counts.sum()
            axes[row, 0].plot(distances[shown], values, ".-",
                              ms=3, lw=.8, color=color, label=f"{side}: {counts.sum():,} {noun}")
            axes[row, 0].text(.98, .95 if side == "bid" else .87,
                              f"{side} shown mass: {mass:.2%}", ha="right",
                              transform=axes[row, 0].transAxes, fontsize=8)
            positive = distances > 0
            tail_counts = counts[positive]
            if len(tail_counts):
                ccdf = np.cumsum(tail_counts[::-1])[::-1] / tail_counts.sum()
                axes[row, 1].loglog(distances[positive], ccdf, color=color,
                                    label=f"{side}: {tail_counts.sum():,} {noun} at D > 0")
        axes[row, 0].axvline(0, color="gray", ls="--", lw=1)
        for col in (0, 1):
            ax = axes[row, col]
            ax.set(title=f"{'Ordinary' if kind == 'add' else 'Replacement'} additions",
                   xlabel=f"Distance from pre-message same-side best ({unit})",
                   ylabel=("Added shares at distance" if shares else "Fraction of additions at distance")
                          if col == 0 else ("Share-weighted P(D >= distance | D > 0)" if shares
                                           else "P(D >= distance | D > 0)"))
            ax.grid(alpha=.15)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8, loc="center right" if col == 0 else "best")
    fig.savefig(output / "placement_distance.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="2026-10-27")
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/project.yaml")
    parser.add_argument("--sessions", type=Path)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--weighting", choices=("events", "shares"), default="events",
                        help="Count adds or sum their sizes; shares are added flow, not resting depth")
    parser.add_argument("--tick-size", type=Decimal,
                        help="Optional verified USD tick size; default distance unit is USD")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    scale, unit = 1_000_000_000, "USD"
    if args.tick_size is not None:
        value = args.tick_size * 1_000_000_000
        if not value.is_finite() or value <= 0 or value != value.to_integral_value():
            parser.error("tick-size must be positive and representable in integer price units")
        scale, unit = int(value), f"ticks; supplied tick = ${args.tick_size}"
    config = load_config(args.config)
    start, end = resolve_session(args, config)
    if start >= end:
        parser.error("start must precede end")
    matches = ([args.input.resolve()] if args.input else sorted(
        (config["paths"]["raw_dir"] / config["data"]["dataset"] / args.symbol)
        .rglob(f"*{args.date.replace('-', '')}.mbo.dbn*")))
    if len(matches) != 1:
        parser.error(f"Expected one input file, found {len(matches)}; specify --input")
    path = matches[0]
    metadata = db.DBNStore.from_file(path)
    try:
        if metadata.dataset != "XNAS.ITCH" or metadata.schema != db.Schema.MBO:
            parser.error("Pre-source-message references currently support XNAS.ITCH MBO only")
        if args.symbol not in metadata.symbols:
            parser.error("Requested symbol absent from input metadata")
    finally:
        metadata.reader.close()
    print(f"Replaying {path.name} from file start; window {start.isoformat()} to {end.isoformat()}",
          flush=True)
    with closing(iter_mbo(path)) as records, closing(
        replay_records(records, capture_event_quotes=True)
    ) as steps:
        groups, skipped = collect_distances(steps, start=start, end=end,
                                           progress_every=1_000_000, weighting=args.weighting)
    if args.tick_size is not None and any(d % scale for h in groups.values() for d in h):
        parser.error("Distances do not align with supplied tick-size; use USD or the correct tick")
    summary = {
        "symbol": args.symbol, "input_file": path.name,
        "start": start.isoformat(), "end": end.isoformat(), "clock": "ts_recv",
        "reference": "Native XNAS source-message pre-state; replacement references precede C/A together. F_LAST still bounds completed replay groups. Not a vendor quote at intermediate records.",
        "distance": "bid: best_bid_before - price; ask: price - best_ask_before",
        "unit": unit,
        "weighting": ("Sum of classified add sizes in shares; replacements count their full new size, including re-added shares"
                      if args.weighting == "shares" else "One sample per classified addition, not per share or second"),
        "weight_unit": args.weighting,
        "skipped_invalid_reference": skipped,
        "groups": {name: {"total": sum(h.values()),
                          "improving": sum(n for d, n in h.items() if d < 0),
                          "at_best": h[0], "deeper": sum(n for d, n in h.items() if d > 0)}
                   for name, h in groups.items()},
    }
    output = args.output_dir or config["paths"]["artifacts_dir"] / "placement" / f"{args.symbol}_{args.date}"
    if args.output_dir is None and args.weighting == "shares":
        output /= "shares"
    output.mkdir(parents=True, exist_ok=True)
    plot_distances(groups, output, scale=scale, unit=unit,
                   title=f"{args.symbol} | {args.date}", weighting=args.weighting)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # Keep exact fixed-point prices for later fitting, independently of plot units.
    (output / "distance_histogram.json").write_text(json.dumps({
        "price_scale": 1_000_000_000,
        "weighting": args.weighting,
        "groups": {name: dict(sorted(h.items())) for name, h in groups.items()},
    }, indent=2) + "\n")
    print(json.dumps({"output_dir": str(output.resolve()), **summary}, indent=2))


if __name__ == "__main__":
    main()
