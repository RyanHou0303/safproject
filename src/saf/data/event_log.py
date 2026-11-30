"""Event-level log for Hawkes fitting (and any model that needs event times).

``EventLogger`` taps the replay stream and writes one row per eligible
classified event in the analysis window to Parquet, in chunks, so memory stays
flat on large days. Eligibility is the Poisson pipeline's mask: a valid
pre-group quote and no snapshot/reset in the group. Rows keep file order.

Columns
=============  ======  =========================================================
ts_recv        int64   receive time, ns since epoch (the model clock)
group          uint32  index of the completed F_LAST group within the window;
                       events sharing it have the same timestamp (ties)
stream         int8    index into ``STREAMS`` (six streams, all price levels)
qr_stream      int8    index into ``QR_STREAMS`` (best-quote streams), -1 if deeper
dist_ticks     int32   signed distance from the same-side pre-group best:
                       (best_bid - p)/tick for bids, (p - best_ask)/tick for asks;
                       negative improves, 0 at the best, positive behind it
size           int32   event size in shares
is_replace     bool    replacement leg
spread_ticks   int16   pre-group spread in ticks
bid_size       int32   pre-group best-bid size
ask_size       int32   pre-group best-ask size
=============  ======  =========================================================

``valid_intervals`` lists [start, end) ns runs with a valid post-group quote,
clipped to the window: the observation periods a Hawkes likelihood integrates
over. They match the exposure used by the Poisson and queue-reactive models.
"""

from __future__ import annotations

import json
from array import array
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from saf.data.queue_state import QR_STREAMS, TICK, best_quote_stream, valid_quote
from saf.data.replay import ReplayStep

STREAMS = ("bid_add", "ask_add", "bid_execution", "ask_execution", "bid_cancel", "ask_cancel")
_S = {name: i for i, name in enumerate(STREAMS)}
_Q = {name: i for i, name in enumerate(QR_STREAMS)}

SCHEMA = pa.schema([
    ("ts_recv", pa.int64()), ("group", pa.uint32()), ("stream", pa.int8()), ("qr_stream", pa.int8()),
    ("dist_ticks", pa.int32()), ("size", pa.int32()), ("is_replace", pa.bool_()),
    ("spread_ticks", pa.int16()), ("bid_size", pa.int32()), ("ask_size", pa.int32()),
])
_TYPECODES = {"ts_recv": "q", "group": "L", "stream": "b", "qr_stream": "b", "dist_ticks": "l",
              "size": "l", "is_replace": "b", "spread_ticks": "h", "bid_size": "l", "ask_size": "l"}


class EventLogger:
    """Stream eligible events in [start_ns, end_ns) to a Parquet file."""

    def __init__(self, path: Path, start_ns: int, end_ns: int, *, chunk_rows: int = 2_000_000):
        self.path = Path(path)
        self.start_ns, self.end_ns = start_ns, end_ns
        self.chunk_rows = chunk_rows
        self._writer: pq.ParquetWriter | None = None
        self._buf = {k: array(t) for k, t in _TYPECODES.items()}
        self.rows = 0
        self.stream_counts = [0] * len(STREAMS)
        self.qr_counts = [0] * len(QR_STREAMS)
        self.valid_intervals: list[tuple[int, int]] = []
        self._group = 0
        self._run_start: int | None = None
        self._last_ts: int | None = None
        self._closed = False

    # ---------------------------------------------------------------- update
    def update(self, step: ReplayStep) -> None:
        ts = int(step.records[-1].ts_recv)
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("Steps must arrive in non-decreasing ts_recv order.")
        self._last_ts = ts

        before = step.quote_before
        if step.events and valid_quote(before):
            snapshot = any(int(r.flags) & 32 for r in step.records)
            reset = any(str(r.action) == "R" for r in step.records)
            if not snapshot and not reset:
                self._log(step, before)

        after_valid = valid_quote(step.quote_after)
        if self._run_start is not None and not after_valid:
            self._close_run(ts)
        elif self._run_start is None and after_valid:
            self._run_start = ts

    def _log(self, step: ReplayStep, before: dict[str, int]) -> None:
        bb, ba = before["bid_price"], before["ask_price"]
        spread = (ba - bb) // TICK
        b = self._buf
        logged = False
        for ev in step.events:
            ets = int(ev.record.ts_recv)
            if not self.start_ns <= ets < self.end_ns:
                continue
            price = int(ev.record.price)
            bid = ev.stream.startswith("bid")
            diff = (bb - price) if bid else (price - ba)
            q = best_quote_stream(ev.stream, price, bb, ba)
            s = _S[ev.stream]
            qi = -1 if q is None else _Q[q]
            b["ts_recv"].append(ets)
            b["group"].append(self._group)
            b["stream"].append(s)
            b["qr_stream"].append(qi)
            b["dist_ticks"].append(diff // TICK)
            b["size"].append(int(ev.record.size))
            b["is_replace"].append(1 if ev.is_replace else 0)
            b["spread_ticks"].append(spread)
            b["bid_size"].append(before["bid_size"])
            b["ask_size"].append(before["ask_size"])
            self.stream_counts[s] += 1
            if qi >= 0:
                self.qr_counts[qi] += 1
            logged = True
        if logged:
            self._group += 1
            if len(b["ts_recv"]) >= self.chunk_rows:
                self._flush()

    def _close_run(self, ts: int) -> None:
        left, right = max(self._run_start, self.start_ns), min(ts, self.end_ns)
        if left < right:
            if self.valid_intervals and self.valid_intervals[-1][1] == left:
                self.valid_intervals[-1] = (self.valid_intervals[-1][0], right)
            else:
                self.valid_intervals.append((left, right))
        self._run_start = None

    # ---------------------------------------------------------------- output
    def _flush(self) -> None:
        n = len(self._buf["ts_recv"])
        if n == 0:
            return
        cols = {k: pa.array(v, type=SCHEMA.field(k).type) if k != "is_replace"
                else pa.array([bool(x) for x in v], type=pa.bool_()) for k, v in self._buf.items()}
        table = pa.table(cols, schema=SCHEMA)
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = pq.ParquetWriter(self.path, SCHEMA, compression="zstd")
        self._writer.write_table(table)
        self.rows += n
        self._buf = {k: array(t) for k, t in _TYPECODES.items()}

    def finish(self) -> None:
        """Close the open valid run at the window end and finalize the file."""
        if self._closed:
            return
        if self._run_start is not None:
            self._close_run(self.end_ns)
        self._flush()
        if self._writer is None:                       # no events: still write an empty, typed file
            pq.write_table(SCHEMA.empty_table(), self.path, compression="zstd")
        else:
            self._writer.close()
        self._closed = True

    def tap(self, steps: Iterable[ReplayStep]) -> Iterator[ReplayStep]:
        for step in steps:
            self.update(step)
            yield step

    def meta(self) -> dict:
        return dict(
            columns={f.name: str(f.type) for f in SCHEMA},
            streams=list(STREAMS), qr_streams=list(QR_STREAMS),
            window_ns=[self.start_ns, self.end_ns],
            valid_intervals_ns=[list(iv) for iv in self.valid_intervals],
            valid_seconds=sum(r - l for l, r in self.valid_intervals) / 1e9,
            rows=self.rows, groups=self._group,
            stream_counts=dict(zip(STREAMS, self.stream_counts)),
            qr_stream_counts=dict(zip(QR_STREAMS, self.qr_counts)),
            eligibility="Valid pre-group quote, no snapshot/reset in the group, ts_recv in the window.",
        )


# ------------------------------------------------------------ Hawkes inputs
# Tie policy (decided 2026-11-29): one event per (F_LAST group, stream). Events of
# one stream inside one exchange group share a timestamp (e.g. a sweep filling
# several resting orders); a point-process likelihood needs distinct times, so
# they are merged into one event with summed size and a merge count. Events of
# different streams in the same group stay separate; a fit must let an event
# excite only events strictly after it.
SELECTIONS = {"all": ("stream", STREAMS), "best": ("qr_stream", QR_STREAMS)}


def collapse_ties(columns: dict[str, np.ndarray], code_column: str) -> dict[str, np.ndarray]:
    """Merge rows sharing (group, code) into one event, keeping file order.

    Input: arrays from ``events.parquet`` including ts_recv, group, size and
    ``code_column``; rows with code -1 (not in the selection) are dropped.
    Output: ts_recv, group, code, size (summed), n_merged, plus the first
    row's value of every other column given.
    """
    code = np.asarray(columns[code_column]).astype(np.int64)
    keep = code >= 0
    cols = {k: np.asarray(v)[keep] for k, v in columns.items()}
    code = code[keep]
    if len(code) == 0:
        out = {k: v[:0] for k, v in cols.items() if k != code_column}
        return {**out, "code": code[:0].astype(np.int8), "n_merged": np.zeros(0, np.int32)}
    key = cols["group"].astype(np.int64) * 16 + code
    order = np.argsort(key, kind="stable")
    ks = key[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    first = order[starts]
    size = np.add.reduceat(cols["size"].astype(np.int64)[order], starts)
    n = np.diff(np.r_[starts, len(ks)]).astype(np.int32)
    back = np.argsort(first, kind="stable")                 # restore file order
    first, size, n = first[back], size[back], n[back]
    out = {k: v[first] for k, v in cols.items() if k not in (code_column, "size")}
    out.update(code=code[first].astype(np.int8), size=size, n_merged=n)
    if np.any(np.diff(out["ts_recv"]) < 0):
        raise ValueError("Event times regress after collapsing; input is not in file order.")
    return out


def load_hawkes_events(day_dir: Path, selection: str = "all", extra_columns: tuple[str, ...] = ()) -> dict:
    """One day's Hawkes input under the tie policy.

    selection: "all" (six all-level streams) or "best" (eight best-quote streams).
    Returns {"ts_recv", "group", "code", "size", "n_merged", *extra_columns,
    "streams": names for code, "valid_intervals_ns": [[start, end), ...]}.
    """
    if selection not in SELECTIONS:
        raise ValueError(f"selection must be one of {sorted(SELECTIONS)}")
    code_column, names = SELECTIONS[selection]
    day_dir = Path(day_dir)
    meta = json.loads((day_dir / "events_meta.json").read_text())
    wanted = list(dict.fromkeys(["ts_recv", "group", "size", code_column, *extra_columns]))
    # Collapse one row group at a time so peak memory stays near one chunk; rows of the last
    # exchange group in a chunk are carried into the next chunk in case the group spans the boundary.
    pf = pq.ParquetFile(day_dir / "events.parquet")
    parts, carry = [], None
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=wanted)
        cols = {name: t.column(name).to_numpy() for name in wanted}
        del t
        if carry is not None:
            cols = {k: np.concatenate([carry[k], cols[k]]) for k in wanted}
        if rg + 1 < pf.num_row_groups and len(cols["group"]):
            cut = int(np.searchsorted(cols["group"], cols["group"][-1], side="left"))
            carry = {k: v[cut:] for k, v in cols.items()}
            cols = {k: v[:cut] for k, v in cols.items()}
        else:
            carry = None
        parts.append(collapse_ties(cols, code_column))
    if not parts:
        empty = {k: np.zeros(0, dtype=f.type.to_pandas_dtype()) for k in wanted for f in [SCHEMA.field(k)]}
        parts.append(collapse_ties(empty, code_column))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    del parts
    if np.any(np.diff(out["ts_recv"]) < 0):
        raise ValueError("Event times regress across row groups.")
    out["streams"] = list(names)
    out["valid_intervals_ns"] = meta["valid_intervals_ns"]
    return out
