#!/usr/bin/env python3
"""Audit saved ordinary-add placements against a separate order-ID ledger.

    .venv/bin/python scripts/audit_placement.py --date 2026-10-27
"""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime
import heapq
from itertools import groupby
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from saf.config import load_config
from saf.data.binning import _to_ns
from saf.data.ingest import iter_mbo
from saf.data.replay import replay_records
from scripts.replay_poisson_day import valid_quote


class Ledger:
    """Independent quote calculation: live order counts per price and lazy heaps."""

    def __init__(self):
        self.orders = {}
        self.levels = {"B": Counter(), "A": Counter()}
        self.heaps = {"B": [], "A": []}

    def best(self, side):
        heap, levels = self.heaps[side], self.levels[side]
        sign = -1 if side == "B" else 1
        while heap and not levels[sign * heap[0]]:
            heapq.heappop(heap)
        return sign * heap[0] if heap else None

    def apply(self, raw):
        action, oid = str(raw.action), int(raw.order_id)
        if action == "R":
            self.__init__()
        elif action in {"C", "M"}:
            side, price, size = self.orders[oid]
            removed = int(raw.size) if action == "C" else size
            if not 0 < removed <= size:
                raise ValueError(f"Invalid reduction for order {oid}")
            if removed == size:
                del self.orders[oid]
                self.levels[side][price] -= 1
            else:
                self.orders[oid] = side, price, size - removed
        if action in {"A", "M"}:
            if oid in self.orders:
                raise ValueError(f"Duplicate live order {oid}")
            side, price, size = str(raw.side), int(raw.price), int(raw.size)
            if side not in self.levels or size <= 0:
                raise ValueError(f"Invalid new order {oid}")
            if not self.levels[side][price]:
                heapq.heappush(self.heaps[side], -price if side == "B" else price)
            self.levels[side][price] += 1
            self.orders[oid] = side, price, size


def audit(steps, start, end):
    ledger = Ledger()
    events = {s: Counter() for s in ("bid_add", "ask_add")}
    shares = {s: Counter() for s in events}
    bands, mismatches = {}, []
    checked = mismatch_count = 0
    first = last = source = None
    for index, step in enumerate(steps, 1):
        raw_last = step.records[-1]
        timestamp = int(raw_last.ts_recv)
        key = (int(raw_last.publisher_id), int(raw_last.instrument_id), int(raw_last.channel_id))
        if source is not None and source != key:
            raise ValueError("Audit requires one source/instrument/channel")
        if last is not None and timestamp < last:
            raise ValueError("Regressing ts_recv")
        source = key
        first = timestamp if first is None else first
        last = timestamp
        quotes = {id(e.record): q for e, q in zip(step.events, step.event_quotes_before, strict=True)
                  if e.stream in events and not e.is_replace}
        for _, records in groupby(step.records, key=lambda r: int(r.sequence)):
            message = list(records)
            bid, ask = ledger.best("B"), ledger.best("A")
            actions = "".join(str(r.action) for r in message)
            for raw in message:
                if id(raw) not in quotes or not start <= int(raw.ts_recv) < end:
                    continue
                quote = quotes[id(raw)]
                if not valid_quote(quote):
                    continue
                checked += 1
                side = str(raw.side)
                name = "bid_add" if side == "B" else "ask_add"
                best = bid if side == "B" else ask
                price, size = int(raw.price), int(raw.size)
                row = {"ts_recv_ns": int(raw.ts_recv), "order_id": int(raw.order_id),
                       "sequence": int(raw.sequence), "source_actions": actions,
                       "price_USD": price / 1e9, "size": size,
                       "bid_before_USD": bid / 1e9 if bid is not None else None,
                       "ask_before_USD": ask / 1e9 if ask is not None else None}
                if (bid != quote["bid_price"] or ask != quote["ask_price"] or actions != "A"):
                    mismatch_count += 1
                    if len(mismatches) < 20:
                        mismatches.append({**row, "production_quote": quote})
                if best is None:
                    continue
                distance = best - price if side == "B" else price - best
                events[name][distance] += 1
                shares[name][distance] += size
                band = ("0.35_to_0.45" if 350_000_000 <= distance <= 450_000_000 else
                        "1.90_to_2.10" if 1_900_000_000 <= distance <= 2_100_000_000 else None)
                if band:
                    group = bands.setdefault(f"{name}/{band}", {
                        "events": 0, "shares": 0, "order_ids": set(),
                        "sizes": Counter(), "minutes": Counter(), "samples": []})
                    group["events"] += 1
                    group["shares"] += size
                    group["order_ids"].add(int(raw.order_id))
                    group["sizes"][size] += 1
                    group["minutes"][(int(raw.ts_recv) - start) // 60_000_000_000] += 1
                    if len(group["samples"]) < 5:
                        row["distance_USD"] = distance / 1e9
                        row["reference_orders"] = [
                            {"order_id": oid, "price_USD": p / 1e9, "remaining_size": n}
                            for oid, (s, p, n) in ledger.orders.items() if s == side and p == best][:5]
                        group["samples"].append(row)
                # All A records are applied below, after their pre-message quote is read.
            for raw in message:
                ledger.apply(raw)
        if index % 1_000_000 == 0:
            print(f"Audited {index:,} completed groups", flush=True)
        if timestamp >= end:
            break
    if first is None or first > start or last < end:
        raise ValueError("Input does not cover the complete analysis window")
    for group in bands.values():
        group["unique_order_ids"] = len(group.pop("order_ids"))
        group["mean_size"] = group["shares"] / group["events"]
        group["most_common_sizes"] = group.pop("sizes").most_common(8)
        group["active_minutes"] = len(group["minutes"])
        group["top_minutes_after_start"] = group.pop("minutes").most_common(5)
    return events, shares, {"checked_ordinary_additions": checked,
                           "reference_or_classification_mismatches": mismatch_count,
                           "mismatch_examples": mismatches, "bands": bands}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="2026-10-27")
    parser.add_argument("--symbol", default="SPY")
    args = parser.parse_args()
    output = ROOT / "artifacts/placement" / f"{args.symbol}_{args.date}"
    summary = json.loads((output / "summary.json").read_text())
    start, end = (_to_ns(datetime.fromisoformat(summary[k])) for k in ("start", "end"))
    config = load_config(ROOT / "configs/project.yaml")
    matches = list((config["paths"]["raw_dir"] / "XNAS.ITCH" / args.symbol)
                   .rglob(summary["input_file"]))
    if len(matches) != 1:
        parser.error(f"Expected one matching raw file, found {len(matches)}")
    with closing(iter_mbo(matches[0])) as raw, closing(
        replay_records(raw, capture_event_quotes=True)
    ) as steps:
        events, shares, report = audit(steps, start, end)
    report["histogram_matches"] = {}
    for weighting, groups, folder in (("events", events, output), ("shares", shares, output / "shares")):
        expected = json.loads((folder / "distance_histogram.json").read_text())["groups"]
        report["histogram_matches"][weighting] = {
            name: dict(h) == {int(d): n for d, n in expected[name].items()}
            for name, h in groups.items()}
    report.update({"symbol": args.symbol, "start": summary["start"], "end": summary["end"],
                   "method": "Separate live-order ledger with order-count price levels and heaps; compare pre-source-message best prices and ordinary A classification",
                   "limitation": "Same raw feed, not independent vendor quotes. First five examples per band are illustrative, not a random sample. Distinct IDs do not identify distinct traders or strategies."})
    path = output / "ordinary_add_audit.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "bands"}, indent=2))
    print("Output:", path)
    if report["reference_or_classification_mismatches"] or not all(
        matched for groups in report["histogram_matches"].values() for matched in groups.values()
    ):
        raise SystemExit("Audit found discrepancies; inspect the report")


if __name__ == "__main__":
    main()
