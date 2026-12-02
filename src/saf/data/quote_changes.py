"""Every change of the best bid or ask price, for event-time move and level-age features.

``QuoteChangeTap`` taps the replay stream like ``GridTap`` and records, at every
group whose post-group best prices differ from the previous group's (or whose
validity changes), the group time and the post-group bid and ask prices (-1 when
the quote is invalid). It uses the same post-group quote and the same
``ts < end`` rule as ``GridTap``'s mid-price changes, so the next-move labels can
be rebuilt from it exactly (``labels_from_changes``), which is the cross-check
run by ``scripts/quote_changes.py``.

Output (``quote_changes.npz``): t_ns[m], bid_px[m], ask_px[m], start_ns, end_ns.
"""
from __future__ import annotations

from array import array
from collections.abc import Iterable, Iterator

import numpy as np

from saf.data.queue_state import valid_quote
from saf.data.replay import ReplayStep

SECOND = 1_000_000_000


class QuoteChangeTap:
    def __init__(self, start_ns: int, end_ns: int):
        self.start_ns, self.end_ns = start_ns, end_ns
        self._prev: tuple[int, int] | None = None
        self._t, self._b, self._a = array("q"), array("q"), array("q")

    def update(self, step: ReplayStep) -> None:
        ts = int(step.records[-1].ts_recv)
        qa = step.quote_after
        cur = (qa["bid_price"], qa["ask_price"]) if valid_quote(qa) else (-1, -1)
        if cur != self._prev and ts < self.end_ns:
            self._t.append(ts)
            self._b.append(cur[0])
            self._a.append(cur[1])
        self._prev = cur

    def tap(self, steps: Iterable[ReplayStep]) -> Iterator[ReplayStep]:
        for step in steps:
            self.update(step)
            yield step

    def arrays(self) -> dict[str, np.ndarray]:
        as_np = lambda x: np.frombuffer(x, dtype=np.int64).copy() if len(x) else np.zeros(0, np.int64)
        return dict(t_ns=as_np(self._t), bid_px=as_np(self._b), ask_px=as_np(self._a),
                    start_ns=np.int64(self.start_ns), end_ns=np.int64(self.end_ns))


def mid_changes(t_ns: np.ndarray, bid_px: np.ndarray, ask_px: np.ndarray):
    """Times and doubled mids (-1 if invalid) at which the mid (or validity) changes."""
    mid = np.where(bid_px < 0, -1, bid_px + ask_px)
    keep = np.ones(len(mid), bool)
    keep[1:] = mid[1:] != mid[:-1]
    return t_ns[keep], mid[keep]


def labels_from_changes(changes: dict, grid_quote: np.ndarray, grid_valid: np.ndarray):
    """Rebuild GridTap's (y_up, delay_s, censored) from the recorded quote changes."""
    t, m = mid_changes(changes["t_ns"], changes["bid_px"], changes["ask_px"])
    n = len(grid_valid)
    grid_t = int(changes["start_ns"]) + np.arange(n, dtype=np.int64) * SECOND
    mid_now = grid_quote[:, 0] + grid_quote[:, 2]
    idx = np.searchsorted(t, grid_t, side="right")
    has_next = idx < len(t)
    j = np.minimum(idx, max(len(t) - 1, 0))
    nxt_mid = np.where(has_next, m[j] if len(t) else -1, -1)
    nxt_t = np.where(has_next, t[j] if len(t) else 0, 0)
    censored = ~grid_valid | ~has_next | (nxt_mid < 0)
    y = np.where(censored, -1, (nxt_mid > mid_now).astype(np.int8)).astype(np.int8)
    delay = np.where(censored, np.nan, (nxt_t - grid_t) / SECOND)
    return y, delay, censored
