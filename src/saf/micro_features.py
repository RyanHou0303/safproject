"""Microstructure features for the next-move logistic models (F1, F2, F4).

All features at grid second k (time t_k = start + k s) use only information at or before t_k, with the same
conventions as the existing features: the quote at t_k is the post-group quote of groups with ts <= t_k, and
flow windows cover whole seconds [k - w, k).

F1  imbalance shape by spread: ``ImbalanceCells`` bins queue imbalance (10 equal bins on [-1, 1] plus a separate
    bin for exactly 0) within each spread group (1, 2, 3+ ticks); cells with too few training rows merge with their
    nearest populated neighbour in the same spread group. (Gould and Bonart 2016, local logistic fits; Stoikov 2018,
    imbalance and spread discretized.)
F2  depletion pressure: shares removed from (R) and added to (J) each best queue over the past w seconds,
    relative to the queue, bid minus ask. (Cont and de Larrard 2013: queue sizes alone suffice only when order
    flow is balanced.)
F4  last move and level age: direction of the last mid-price change, time since it, and the age of the current
    best bid and ask levels. (Robert and Rosenbaum 2011, alternations vs. continuations; Huang, Lehalle and
    Rosenbaum 2015, mean-reverting reference price; Cont and de Larrard 2013, fresh queues after a move.)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from saf.data.quote_changes import SECOND, mid_changes

# Best-quote stream codes in events.parquet (QR_STREAMS order)
BID_IN, ASK_IN = (0, 6), (1, 7)          # joins and improvements
BID_OUT, ASK_OUT = (2, 4), (3, 5)        # executions and cancellations at the best
AGE_CAP_S = 3600.0


# ------------------------------------------------------------------ F1
class ImbalanceCells:
    """Imbalance bin x spread group cells, fitted on training rows."""

    EDGES = np.round(np.linspace(-0.8, 0.8, 9), 10)     # interior edges of 10 bins on [-1, 1]
    ORDER = [0, 1, 2, 3, 4, 10, 5, 6, 7, 8, 9]           # bins left to right; 10 is "exactly 0"

    def __init__(self, min_rows: int = 500):
        self.min_rows = min_rows
        self.mapping: dict[int, int] | None = None
        self.columns: list[int] | None = None

    @classmethod
    def raw_cell(cls, imbalance, spread_ticks) -> np.ndarray:
        imb = np.asarray(imbalance, float)
        b = np.digitize(imb, cls.EDGES)
        b = np.where(imb == 0, 10, b)
        g = np.clip(np.asarray(spread_ticks), 1, 3).astype(int) - 1
        return g * 11 + b

    def fit(self, imbalance, spread_ticks) -> "ImbalanceCells":
        counts = pd.Series(self.raw_cell(imbalance, spread_ticks)).value_counts()
        mapping = {}
        for g in range(3):
            cells = [g * 11 + b for b in self.ORDER]
            ok = [c for c in cells if counts.get(c, 0) >= self.min_rows]
            if not ok:                                        # no populated cell: rows fall to the reference
                mapping.update({c: -1 for c in cells})
                continue
            pos = {c: i for i, c in enumerate(cells)}
            for c in cells:                                   # nearest populated cell in the same spread group
                mapping[c] = min(ok, key=lambda o: (abs(pos[o] - pos[c]), pos[o]))
        kept = sorted(set(mapping.values()) - {-1})
        ref = max(kept, key=lambda c: sum(counts.get(k, 0) for k, v in mapping.items() if v == c))
        self.mapping, self.columns, self.reference = mapping, [c for c in kept if c != ref], ref
        return self

    def transform(self, imbalance, spread_ticks) -> np.ndarray:
        if self.mapping is None:
            raise RuntimeError("fit first")
        cell = pd.Series(self.raw_cell(imbalance, spread_ticks)).map(self.mapping).to_numpy()
        return (cell[:, None] == np.asarray(self.columns)[None, :]).astype(float)

    def labels(self) -> list[str]:
        names = ["(-1,-.8)", "[-.8,-.6)", "[-.6,-.4)", "[-.4,-.2)", "[-.2,0)", "[0,.2)", "[.2,.4)", "[.4,.6)",
                 "[.6,.8)", "[.8,1]", "=0"]
        return [f"{['1t', '2t', '3+t'][c // 11]} {names[c % 11]}" for c in self.columns]


# ------------------------------------------------------------------ F2
def best_flow_shares(events_path: Path, start_ns: int, n: int) -> np.ndarray:
    """Per-second shares at the best: [n, 4] = bid in, ask in, bid out, ask out."""
    e = pd.read_parquet(events_path, columns=["ts_recv", "qr_stream", "size"],
                        filters=[("qr_stream", ">=", 0)])
    sec = ((e.ts_recv.to_numpy() - start_ns) // SECOND).astype(np.int64)
    ok = (sec >= 0) & (sec < n)
    sec, code, size = sec[ok], e.qr_stream.to_numpy()[ok], e["size"].to_numpy()[ok].astype(float)
    out = np.zeros((n, 4))
    for j, codes in enumerate((BID_IN, ASK_IN, BID_OUT, ASK_OUT)):
        m = np.isin(code, codes)
        out[:, j] = np.bincount(sec[m], weights=size[m], minlength=n)[:n]
    return out


def depletion_features(shares: np.ndarray, bid_size, ask_size, windows=(1, 10)) -> dict[str, np.ndarray]:
    """Removal fraction R/(q+R) and net flow (J-R)/(q+R) over the past w seconds, bid minus ask."""
    n = len(shares)
    csum = np.vstack([np.zeros((1, 4)), np.cumsum(shares, 0)])
    k = np.arange(n)
    qb, qa = np.asarray(bid_size, float), np.asarray(ask_size, float)
    out = {}
    for w in windows:
        f = csum[k] - csum[np.maximum(k - w, 0)]
        jb, ja, rb, ra = f[:, 0], f[:, 1], f[:, 2], f[:, 3]
        db, da = np.maximum(qb + rb, 1.0), np.maximum(qa + ra, 1.0)
        out[f"dep{w}"] = rb / db - ra / da
        out[f"net{w}"] = (jb - rb) / db - (ja - ra) / da
    return out


# ------------------------------------------------------------------ F4
def move_features(changes: dict, n: int, spread_ticks) -> dict[str, np.ndarray]:
    """Last mid move (sign, decay with time since) and the age of the current best levels."""
    start = int(changes["start_ns"])
    grid_t = start + np.arange(n, dtype=np.int64) * SECOND
    t_all, bid, ask = changes["t_ns"], changes["bid_px"], changes["ask_px"]

    t, m = mid_changes(t_all, bid, ask)
    sign = np.zeros(len(m))
    if len(m) > 1:
        both = (m[1:] >= 0) & (m[:-1] >= 0)
        sign[1:] = np.where(both, np.sign(m[1:] - m[:-1]), 0.0)
    j = np.searchsorted(t, grid_t, side="right") - 1
    has = j >= 0
    last_dir = np.where(has, sign[np.maximum(j, 0)], 0.0)
    since = np.where(has, (grid_t - t[np.maximum(j, 0)]) / SECOND, AGE_CAP_S)

    def age(px):
        keep = np.ones(len(px), bool)
        keep[1:] = px[1:] != px[:-1]
        tc = t_all[keep]
        i = np.searchsorted(tc, grid_t, side="right") - 1
        return np.minimum(np.where(i >= 0, (grid_t - tc[np.maximum(i, 0)]) / SECOND, AGE_CAP_S), AGE_CAP_S)

    age_b, age_a = age(bid), age(ask)
    since = np.minimum(since, AGE_CAP_S)
    one_tick = (np.asarray(spread_ticks) == 1).astype(float)
    return {
        "last_dir": last_dir,
        "last_dir_x_logsince": last_dir * np.log1p(since),
        "last_dir_x_1tick": last_dir * one_tick,
        "level_age_diff": np.log1p(age_b) - np.log1p(age_a),
        "fresh_bid": (age_b < 1.0).astype(float),
        "fresh_ask": (age_a < 1.0).astype(float),
    }


F2_COLUMNS = ["dep1", "net1", "dep10", "net10"]
F4_COLUMNS = ["last_dir", "last_dir_x_logsince", "last_dir_x_1tick", "level_age_diff", "fresh_bid", "fresh_ask"]


def add_micro_features(df: pd.DataFrame, day_dir: Path, grid_quote: np.ndarray, start_ns: int) -> pd.DataFrame:
    """Add F2 and F4 columns to a per-day design frame (rows indexed by grid second ``k``)."""
    n = len(grid_quote)
    q = grid_quote.astype(float)
    spread = np.round((q[:, 2] - q[:, 0]) / 1e7)
    dep = depletion_features(best_flow_shares(day_dir / "events.parquet", start_ns, n), q[:, 1], q[:, 3])
    ch = dict(np.load(day_dir / "quote_changes.npz"))
    assert int(ch["start_ns"]) == int(start_ns), "quote_changes.npz window differs from grid.npz"
    mv = move_features(ch, n, spread)
    k = df["k"].to_numpy()
    for name, v in {**dep, **mv}.items():
        df[name] = v[k]
    return df
