"""Queue-reactive arrival rates: lambda(state, stream) = count / state exposure seconds.

Inputs are the per-day arrays written by ``scripts/extract_queue_reactive.py``
(see ``saf.data.queue_state``): exposure_ns[bins, spread, bid, ask] and
counts[bins, spread, bid, ask, stream] on a fine share grid.

Workflow (training days only for anything fitted):

1. ``load_days`` sums days (or keeps them separate for evaluation).
2. ``quantile_groups`` picks coarse size buckets per side with roughly equal
   training exposure; ``coarsen`` maps fine buckets onto them.
3. ``fit_rates`` divides counts by exposure per coarse state. States with less
   than ``min_exposure_s`` seconds fall back to the pooled rate of their spread
   group, so no state gets a rate from a handful of seconds.
4. ``evaluate`` scores held-out days with the Poisson log-likelihood of each
   cell's count given its exposure, for a constant rate, a time-of-day rate,
   queue-reactive rates, and queue-reactive x time-of-day.

Summing Poisson counts over intervals with the same rate gives a Poisson count
with mean rate x total exposure, so cell-level aggregation is exact for every
model whose rate is constant within a cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

from saf.data.queue_state import QR_STREAMS, SIZE_EDGES, SPREAD_LABELS

NS = 1_000_000_000


@dataclass
class QRData:
    exposure_s: np.ndarray      # [bins, spread, bid, ask]
    counts: np.ndarray          # [bins, spread, bid, ask, stream]
    size_sum: np.ndarray        # [stream]
    event_count: np.ndarray     # [stream]

    @property
    def n_bins(self) -> int:
        return self.exposure_s.shape[0]


def load_day(path: Path) -> QRData:
    z = np.load(path)
    if tuple(z["streams"]) != QR_STREAMS or not np.array_equal(z["size_edges"], SIZE_EDGES):
        raise ValueError(f"{path} was written with a different stream list or size grid.")
    return QRData(z["exposure_ns"] / NS, z["counts"].astype(np.int64),
                  z["size_sum"].astype(np.int64), z["event_count"].astype(np.int64))


def load_days(paths: list[Path], n_bins: int | None = None) -> QRData:
    """Sum days. Shorter (early-close) days are padded with zero exposure."""
    days = [load_day(p) for p in paths]
    nb = n_bins or max(d.n_bins for d in days)
    exp = np.zeros((nb,) + days[0].exposure_s.shape[1:])
    cnt = np.zeros((nb,) + days[0].counts.shape[1:], dtype=np.int64)
    for d in days:
        exp[: d.n_bins] += d.exposure_s[:nb]
        cnt[: d.n_bins] += d.counts[:nb]
    return QRData(exp, cnt, sum(d.size_sum for d in days), sum(d.event_count for d in days))


def average_event_size(data: QRData) -> pd.Series:
    return pd.Series(data.size_sum / np.maximum(data.event_count, 1), index=QR_STREAMS, name="avg_shares")


# ------------------------------------------------------------------ bucketing
def quantile_groups(data: QRData, side: str, n: int) -> list[int]:
    """Fine-bucket start indices for n coarse buckets with ~equal training exposure on one side."""
    axis = (0, 1, 3) if side == "bid" else (0, 1, 2)
    marg = data.exposure_s.sum(axis=axis)
    cdf = np.cumsum(marg) / marg.sum()
    starts = [0]
    for q in np.arange(1, n) / n:
        i = int(np.searchsorted(cdf, q, side="right")) + 1
        if starts[-1] < i < len(marg):
            starts.append(i)
    return starts


def group_labels(starts: list[int]) -> list[str]:
    """Share ranges of coarse buckets, e.g. '[1,100)', '[100,156)', '[24,414+)'."""
    edges = SIZE_EDGES.tolist()
    out = []
    for j, s in enumerate(starts):
        lo = edges[s]
        if j + 1 < len(starts):
            out.append(f"[{lo:,},{edges[starts[j + 1]]:,})")
        else:
            out.append(f"{lo:,}+")
    return out


def coarsen(data: QRData, bid_starts: list[int], ask_starts: list[int]) -> QRData:
    """Sum fine size buckets into coarse ones (bid axis 2, ask axis 3)."""
    def red(x):
        return np.add.reduceat(np.add.reduceat(x, bid_starts, axis=2), ask_starts, axis=3)
    return QRData(red(data.exposure_s), red(data.counts), data.size_sum, data.event_count)


# -------------------------------------------------------------------- fitting
def fit_rates(data: QRData, *, by_tod: bool = False, min_exposure_s: float = 60.0):
    """Queue-reactive rates per state (and time-of-day bin if by_tod).

    Returns (rates, exposure_s, backed_off):
      rates[(bins,) spread, bid, ask, stream] in events/second,
      backed_off: True where the state had < min_exposure_s and uses the pooled
      spread-group rate (pooled over sizes, and over bins if by_tod is False).
    """
    exp, cnt = data.exposure_s, data.counts.astype(float)
    if not by_tod:
        exp, cnt = exp.sum(0), cnt.sum(0)
    size_axes = (2, 3) if by_tod else (1, 2)          # bid and ask axes, same for counts and exposure
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = cnt / exp[..., None]
        pooled = cnt.sum(axis=size_axes, keepdims=True) / exp.sum(axis=size_axes, keepdims=True)[..., None]
    thin = exp < min_exposure_s
    rates = np.where(thin[..., None], np.broadcast_to(pooled, raw.shape), raw)
    return np.nan_to_num(rates), exp, thin


def rates_table(rates: np.ndarray, exposure_s: np.ndarray, backed_off: np.ndarray,
                bid_labels: list[str], ask_labels: list[str]) -> pd.DataFrame:
    """Long table of state-only rates: one row per (spread, bid bucket, ask bucket)."""
    rows = []
    for s in range(rates.shape[0]):
        for b in range(rates.shape[1]):
            for a in range(rates.shape[2]):
                row = dict(spread=SPREAD_LABELS[s], bid_bucket=b, bid_shares=bid_labels[b],
                           ask_bucket=a, ask_shares=ask_labels[a], exposure_s=exposure_s[s, b, a],
                           backed_off=bool(backed_off[s, b, a]))
                row.update(dict(zip(QR_STREAMS, rates[s, b, a])))
                rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- evaluation
def poisson_loglik(counts: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Per-stream sum of log P(n | mean) over cells; cells with zero mean and zero count add 0."""
    mean = np.maximum(mean, 1e-300)
    ll = counts * np.log(mean) - mean - gammaln(counts + 1)
    return ll.reshape(-1, counts.shape[-1]).sum(0)


def evaluate(train: QRData, valid: QRData, *, min_exposure_s: float = 60.0) -> pd.DataFrame:
    """Held-out Poisson log-likelihood per validation exposure second, by stream.

    Models, all fitted on ``train`` only:
      constant   one rate per stream
      tod        one rate per time-of-day bin
      qr         one rate per (spread, bid bucket, ask bucket) state
      qr_x_tod   qr rate x training time-of-day factor (tod rate / constant rate)
    """
    nb = valid.n_bins
    e_tr, c_tr = train.exposure_s, train.counts.astype(float)
    const = c_tr.sum((0, 1, 2, 3)) / e_tr.sum()
    tod = c_tr.sum((1, 2, 3)) / e_tr.sum((1, 2, 3))[:, None]                 # [bins, stream]
    qr, _, _ = fit_rates(train, by_tod=False, min_exposure_s=min_exposure_s)  # [s, b, a, stream]
    with np.errstate(invalid="ignore", divide="ignore"):
        factor = np.nan_to_num(tod / const)                                   # [bins, stream]

    e_va, c_va = valid.exposure_s, valid.counts
    means = {
        "constant": e_va[..., None] * const,
        "tod": e_va[..., None] * tod[:nb, None, None, None, :],
        "qr": e_va[..., None] * qr[None],
        "qr_x_tod": e_va[..., None] * qr[None] * factor[:nb, None, None, None, :],
    }
    seconds = e_va.sum()
    out = pd.DataFrame({m: poisson_loglik(c_va, mu) / seconds for m, mu in means.items()}, index=QR_STREAMS)
    out.index.name = "stream"
    for m in ("tod", "qr", "qr_x_tod"):
        out[f"gain_{m}"] = out[m] - out["constant"]
    out["validation_events"] = c_va.reshape(-1, c_va.shape[-1]).sum(0)
    return out
