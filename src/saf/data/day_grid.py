"""One-second quote grid, next-move labels, best-quote flows and placement distances.

``GridTap`` taps the replay stream (like ``QueueStateAccumulator`` and
``EventLogger``) and records, for the analysis window [start, end):

* **grid**: the quote prevailing at each 1-second grid time t (the post-group
  quote of the last group strictly before t, when valid), and the direction and
  delay of the first later mid-price change. A grid point is censored when its
  quote is invalid, when no change occurs before the window end, or when the
  quote becomes invalid before the next change.
* **top counts**: per-second arrivals of the six streams at the best quote,
  measured against the pre-group quote: additions at or inside the same-side
  best, executions and cancellations at the same-side best.
* **placement**: the signed distance in ticks of every eligible addition from
  the same-side pre-group best, (best_bid - p)/tick for bids and
  (p - best_ask)/tick for asks (negative improves, 0 joins, positive is
  behind), with side, replacement flag and second index.

Eligibility is the Poisson pipeline's mask: a valid pre-group quote, no
snapshot or reset record in the group, and ``ts_recv`` inside the window.
Mid-price changes are tracked on the post-group quote at group times before
the window end.

Outputs (``arrays()``), written by ``scripts/process_days.py``:
  grid.npz       quote[n, 4] (bid_px, bid_sz, ask_px, ask_sz), valid[n], y_up[n]
                 (1 up, 0 down, -1 censored), delay_s[n], censored[n], start_ns
  placement.npz  dist[m] int64 ticks, side[m] (0 bid, 1 ask), replace[m], sec[m]
  top counts     [n, 6] in STREAMS order, saved with the pipeline's all-level
                 per-second counts in seconds.npz
"""

from __future__ import annotations

from array import array
from collections.abc import Iterable, Iterator

import numpy as np

from saf.data.queue_state import TICK, valid_quote
from saf.data.replay import ReplayStep
from saf.models.poisson import STREAMS

SECOND = 1_000_000_000
_S = {name: i for i, name in enumerate(STREAMS)}


class GridTap:
    """Record the 1-second grid, labels, best-quote flows and placements for one day."""

    def __init__(self, start_ns: int, end_ns: int):
        if end_ns <= start_ns:
            raise ValueError("Window must have positive length.")
        self.start_ns, self.end_ns = start_ns, end_ns
        self.n = (end_ns - start_ns) // SECOND
        self.grid_quote = np.zeros((self.n, 4), dtype=np.int64)
        self.grid_valid = np.zeros(self.n, dtype=bool)
        self.top = np.zeros((self.n, len(STREAMS)), dtype=np.int64)
        self._k = 0
        self._cur: dict[str, int] | None = None
        self._prev_mid: int | None = None
        self._change_t = array("q")
        self._change_mid = array("q")          # 2 * mid, or -1 when the quote became invalid
        self._pl_dist = array("q")
        self._pl_side = array("b")
        self._pl_repl = array("b")
        self._pl_sec = array("l")
        self.offgrid_adds = 0
        self._done = False

    # ---------------------------------------------------------------- update
    def _fill_grid(self, upto_ns: int) -> None:
        q = self._cur
        while self._k < self.n and self.start_ns + self._k * SECOND < upto_ns:
            if q is not None:
                self.grid_quote[self._k] = (q["bid_price"], q["bid_size"], q["ask_price"], q["ask_size"])
                self.grid_valid[self._k] = True
            self._k += 1

    def update(self, step: ReplayStep) -> None:
        if self._done:
            raise RuntimeError("GridTap already finished.")
        ts = int(step.records[-1].ts_recv)
        self._fill_grid(ts)
        qb = step.quote_before
        if step.events and valid_quote(qb):
            snapshot = any(int(r.flags) & 32 for r in step.records)
            reset = any(str(r.action) == "R" for r in step.records)
            if not snapshot and not reset:
                self._record(step, qb)
        qa = step.quote_after
        self._cur = qa if valid_quote(qa) else None
        mid = None if self._cur is None else self._cur["bid_price"] + self._cur["ask_price"]
        if mid != self._prev_mid and ts < self.end_ns:
            self._change_t.append(ts)
            self._change_mid.append(-1 if mid is None else mid)
        self._prev_mid = mid

    def _record(self, step: ReplayStep, qb: dict[str, int]) -> None:
        bb, ba = qb["bid_price"], qb["ask_price"]
        for ev in step.events:
            ets = int(ev.record.ts_recv)
            if not self.start_ns <= ets < self.end_ns:
                continue
            sec = (ets - self.start_ns) // SECOND
            price = int(ev.record.price)
            bid = ev.stream.startswith("bid")
            best = bb if bid else ba
            if ev.stream.endswith("_add"):
                at_or_inside = price >= best if bid else price <= best
                diff = (best - price) if bid else (price - best)
                if diff % TICK:
                    self.offgrid_adds += 1
                self._pl_dist.append(diff // TICK)
                self._pl_side.append(0 if bid else 1)
                self._pl_repl.append(1 if ev.is_replace else 0)
                self._pl_sec.append(sec)
            else:
                at_or_inside = price == best
            if at_or_inside:
                self.top[sec, _S[ev.stream]] += 1

    def finish(self) -> None:
        """Fill the remaining grid points with the last quote (the replay may stop at the window end)."""
        if not self._done:
            self._fill_grid(self.end_ns)
            self._done = True

    def tap(self, steps: Iterable[ReplayStep]) -> Iterator[ReplayStep]:
        for step in steps:
            self.update(step)
            yield step

    # ---------------------------------------------------------------- output
    def labels(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(y_up int8, delay_s float, censored bool) for each grid point."""
        t = np.frombuffer(self._change_t, dtype=np.int64) if len(self._change_t) else np.zeros(0, np.int64)
        m = np.frombuffer(self._change_mid, dtype=np.int64) if len(self._change_mid) else np.zeros(0, np.int64)
        grid_t = self.start_ns + np.arange(self.n, dtype=np.int64) * SECOND
        mid_now = self.grid_quote[:, 0] + self.grid_quote[:, 2]
        idx = np.searchsorted(t, grid_t, side="right")
        has_next = idx < len(t)
        j = np.minimum(idx, max(len(t) - 1, 0))
        nxt_mid = np.where(has_next, m[j] if len(t) else -1, -1)
        nxt_t = np.where(has_next, t[j] if len(t) else 0, 0)
        censored = ~self.grid_valid | ~has_next | (nxt_mid < 0)
        y = np.where(censored, -1, (nxt_mid > mid_now).astype(np.int8))
        delay = np.where(censored, np.nan, (nxt_t - grid_t) / SECOND)
        return y.astype(np.int8), delay, censored

    @property
    def mid_changes(self) -> int:
        return len(self._change_t)

    def arrays(self) -> dict[str, dict[str, np.ndarray]]:
        self.finish()
        y, delay, censored = self.labels()
        return dict(
            grid=dict(quote=self.grid_quote, valid=self.grid_valid, y_up=y, delay_s=delay,
                      censored=censored, start_ns=np.int64(self.start_ns)),
            placement=dict(dist=np.frombuffer(self._pl_dist, dtype=np.int64).copy() if len(self._pl_dist) else np.zeros(0, np.int64),
                           side=np.asarray(self._pl_side, dtype=np.int8),
                           replace=np.asarray(self._pl_repl, dtype=np.int8),
                           sec=np.asarray(self._pl_sec, dtype=np.int32)),
            top_counts=self.top,
        )
