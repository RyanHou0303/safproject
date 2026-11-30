"""State exposure and state-conditioned arrival counts for queue-reactive rates.

A queue-reactive model needs, for every best-queue state, both the number of
arrivals that occurred while the book was in that state and the time the book
spent there (including time with no arrivals). This module accumulates both in
one streaming pass over ``ReplayStep`` objects.

State = (spread group, best-bid size bucket, best-ask size bucket), recorded on
a fine logarithmic share grid so coarse buckets can be chosen later from
training data without replaying again.

Observation mask (same as ``scripts/replay_poisson_day.analyze_steps``):
- exposure uses each group's post-group quote until the next group, when that
  quote is valid (positive sizes and prices, bid < ask);
- arrivals use the pre-group quote, and count only when it is valid and the
  group contains no snapshot or reset record.
So the state an arrival is credited to is exactly the state whose dwell time
was accumulating when it arrived.

Streams are events at the best quote, measured against the pre-group quote:

=================  ==========================================================
``bid_join``       bid addition at the best bid price
``ask_join``       ask addition at the best ask price
``bid_execution``  execution against a resting bid at the best bid
``ask_execution``  execution against a resting ask at the best ask
``bid_cancel``     bid cancellation at the best bid
``ask_cancel``     ask cancellation at the best ask
``bid_improve``    bid addition inside the spread (creates a new best bid)
``ask_improve``    ask addition inside the spread (creates a new best ask)
=================  ==========================================================

Events deeper in the book are not counted. Replacement legs are included, as in
the Poisson baseline. Counts are arrivals, not shares; summed sizes per stream
are kept so an average event size can be derived.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator

import numpy as np

from saf.data.replay import ReplayStep

QR_STREAMS = (
    "bid_join", "ask_join",
    "bid_execution", "ask_execution",
    "bid_cancel", "ask_cancel",
    "bid_improve", "ask_improve",
)
SPREAD_LABELS = ("1 tick", "2 ticks", "3+ ticks")
TICK = 10_000_000  # $0.01 in 1e-9 fixed-point price units
UNDEF = 2**63 - 1

# Fine share grid: [1, 100), then geometric with ratio 1.25 from 100 shares. The
# last bucket is open-ended. Bucket i covers [SIZE_EDGES[i], SIZE_EDGES[i+1]).
SIZE_EDGES = np.concatenate([[1], np.unique(np.round(100 * 1.25 ** np.arange(42)))]).astype(np.int64)

_EDGES = SIZE_EDGES.tolist()
_IDX = {name: i for i, name in enumerate(QR_STREAMS)}


def valid_quote(quote: dict[str, int] | None) -> bool:
    """Positive depth, finite prices, strictly positive spread."""
    return bool(
        quote is not None
        and 0 < quote["bid_price"] < quote["ask_price"] < UNDEF
        and quote["bid_size"] > 0
        and quote["ask_size"] > 0
    )


def size_bucket(size: int) -> int:
    return bisect_right(_EDGES, size) - 1


def best_quote_stream(stream: str, price: int, best_bid: int, best_ask: int) -> str | None:
    """Map a classified event to its best-quote stream, or None if it is deeper in the book.

    Prices are compared with the pre-group quote. Additions at the same-side best
    are joins; additions inside the spread are improvements. Executions and
    cancellations count only at the same-side best price.
    """
    bid = stream.startswith("bid")
    kind = stream.split("_", 1)[1]
    best = best_bid if bid else best_ask
    if kind == "add":
        if price == best:
            return "bid_join" if bid else "ask_join"
        if (price > best_bid) if bid else (price < best_ask):
            return "bid_improve" if bid else "ask_improve"
        return None
    return stream if price == best else None


def state_key(quote: dict[str, int] | None) -> tuple[int, int, int] | None:
    """(spread group, bid bucket, ask bucket), or None outside the observation mask."""
    if not valid_quote(quote):
        return None
    ticks = (quote["ask_price"] - quote["bid_price"]) // TICK
    return (min(max(ticks, 1), 3) - 1, size_bucket(quote["bid_size"]), size_bucket(quote["ask_size"]))


class QueueStateAccumulator:
    """Accumulate state exposure (ns) and state-conditioned counts for one source-day.

    Arrays (n_bins = time-of-day bins, K = len(SIZE_EDGES)):
      exposure_ns[n_bins, 3, K, K]
      counts[n_bins, 3, K, K, 8]          streams in QR_STREAMS order
      size_sum[8], event_count[8]         shares and arrivals per stream (all states)

    Use ``tap(steps)`` to pass steps through to another consumer, then ``finish()``.
    """

    def __init__(self, start_ns: int, end_ns: int, bin_seconds: int = 900):
        if end_ns <= start_ns:
            raise ValueError("Window must have positive length.")
        self.start_ns, self.end_ns = start_ns, end_ns
        self.bin_ns = bin_seconds * 1_000_000_000
        self.bin_seconds = bin_seconds
        n_bins = -(-(end_ns - start_ns) // self.bin_ns)
        k = len(SIZE_EDGES)
        self.exposure_ns = np.zeros((n_bins, 3, k, k), dtype=np.int64)
        self.counts = np.zeros((n_bins, 3, k, k, len(QR_STREAMS)), dtype=np.int64)
        self.size_sum = np.zeros(len(QR_STREAMS), dtype=np.int64)
        self.event_count = np.zeros(len(QR_STREAMS), dtype=np.int64)
        self._key: tuple[int, int, int] | None = None
        self._run_start = 0
        self._last_ts: int | None = None
        self._last_quote: dict[str, int] | None = None
        self._last_after_key: tuple[int, int, int] | None = None
        self._done = False

    # -------------------------------------------------------------- exposure
    def _add_exposure(self, key: tuple[int, int, int], left: int, right: int) -> None:
        left, right = max(left, self.start_ns), min(right, self.end_ns)
        s, b, a = key
        while left < right:
            i = (left - self.start_ns) // self.bin_ns
            edge = self.start_ns + (i + 1) * self.bin_ns
            seg = min(right, edge)
            self.exposure_ns[i, s, b, a] += seg - left
            left = seg

    # ---------------------------------------------------------------- update
    def update(self, step: ReplayStep) -> None:
        if self._done:
            raise RuntimeError("Accumulator already finished.")
        ts = int(step.records[-1].ts_recv)
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("Steps must arrive in non-decreasing ts_recv order.")
        self._last_ts = ts

        before = step.quote_before
        if step.events and valid_quote(before):
            snapshot = any(int(r.flags) & 32 for r in step.records)
            reset = any(str(r.action) == "R" for r in step.records)
            if not snapshot and not reset:
                self._count(step, before)

        after = step.quote_after
        if after != self._last_quote:          # most groups only touch deeper levels
            self._last_quote = None if after is None else after.copy()
            self._last_after_key = state_key(after)
        new_key = self._last_after_key
        if new_key != self._key:
            if self._key is not None:
                self._add_exposure(self._key, self._run_start, ts)
            self._key, self._run_start = new_key, ts

    def _count(self, step: ReplayStep, before: dict[str, int]) -> None:
        key = None
        bb, ba = before["bid_price"], before["ask_price"]
        for ev in step.events:
            ets = int(ev.record.ts_recv)
            if not self.start_ns <= ets < self.end_ns:
                continue
            name = best_quote_stream(ev.stream, int(ev.record.price), bb, ba)
            if name is None:
                continue
            if key is None:
                key = state_key(before)
            j = _IDX[name]
            i_bin = (ets - self.start_ns) // self.bin_ns
            self.counts[i_bin, key[0], key[1], key[2], j] += 1
            self.size_sum[j] += int(ev.record.size)
            self.event_count[j] += 1

    def finish(self) -> None:
        """Close the open dwell interval at the window end."""
        if self._done:
            return
        if self._key is not None and self._last_ts is not None:
            self._add_exposure(self._key, self._run_start, self.end_ns)
        self._key = None
        self._done = True

    def tap(self, steps: Iterable[ReplayStep]) -> Iterator[ReplayStep]:
        """Record each step, then pass it through unchanged."""
        for step in steps:
            self.update(step)
            yield step

    # ---------------------------------------------------------------- output
    def arrays(self) -> dict[str, np.ndarray]:
        return dict(
            exposure_ns=self.exposure_ns, counts=self.counts,
            size_sum=self.size_sum, event_count=self.event_count,
            size_edges=SIZE_EDGES, streams=np.array(QR_STREAMS),
            spread_labels=np.array(SPREAD_LABELS),
            start_ns=np.int64(self.start_ns), end_ns=np.int64(self.end_ns),
            bin_seconds=np.int64(self.bin_seconds),
        )
