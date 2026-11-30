"""Shared best-queue simulator: probability that the next mid-price move is up.

Every arrival model (Poisson time of day, queue-reactive x time of day, Hawkes) drives the same
two best queues with the same rules, so forecasts differ only through the arrival intensities.

State at a forecast point (a 1-second grid time t): best-bid size, best-ask size and spread in
ticks from the observed quote prevailing at t, the time-of-day bin of t, and, for Hawkes, the
excitation left by observed events strictly before t. Nothing after t is read.

Events are the eight best-quote streams (``QR_STREAMS``). A path runs until the first mid-price
change, which is the label being forecast, so no price-reset rule is needed:

=================  ================================================================
join               own queue += size draw (shares)
execution, cancel  removes a fraction r of the own queue; r >= 1 empties it
                   (bid empties -> mid down, ask empties -> mid up)
improve            new best price inside the spread (bid -> up, ask -> down);
                   impossible at a 1-tick spread, so its intensity is set to 0 there
=================  ================================================================

Sizes come from training events (``SizeSampler``), conditioned on stream and the own-queue
bucket: joins in shares, removals as the fraction of the own queue they took. Sampling the
fraction reproduces the observed per-event depletion probability in each bucket. Poisson and
queue-reactive rates count raw rows, so they use raw-row sizes; the Hawkes model counts events
after the tie policy (one event per exchange group and stream), so it uses merged sizes.

Within a path the spread and the time-of-day bin stay fixed (the spread cannot change without
a mid change; paths last well under a bin). Paths still open at ``t_cap`` are unfinished and
count as half up. With n_up, n_open out of N paths the forecast is

    p = (n_up + 0.5 n_open + 0.5) / (N + 1),

which is never 0 or 1. Each chunk of points draws from its own child of one SeedSequence, so
results do not depend on the number of workers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from saf.data.queue_state import QR_STREAMS, SIZE_EDGES
from saf.models import queue_reactive as qrm
from saf.models.hawkes import HawkesModel, Session, _source_states

UP, DOWN, OPEN = 1, 0, -1
N_STREAMS = len(QR_STREAMS)
SIDE = np.array([i % 2 for i in range(N_STREAMS)])           # 0 bid, 1 ask (QR_STREAMS alternate)
IS_JOIN = np.array([s.endswith("_join") for s in QR_STREAMS])
IS_REMOVE = np.array([s.endswith(("_execution", "_cancel")) for s in QR_STREAMS])
IS_IMPROVE = np.array([s.endswith("_improve") for s in QR_STREAMS])


# ============================================================ start states
@dataclass
class StartState:
    """Observed state at each forecast point (arrays of length n)."""

    bid_size: np.ndarray
    ask_size: np.ndarray
    spread_ticks: np.ndarray
    tod_bin: np.ndarray
    excitation: np.ndarray | None = None     # [n, D, K] Hawkes S_jk(t), D in QR_STREAMS order

    def __len__(self) -> int:
        return len(self.bid_size)

    def take(self, idx: np.ndarray) -> StartState:
        return StartState(self.bid_size[idx], self.ask_size[idx], self.spread_ticks[idx], self.tod_bin[idx],
                          None if self.excitation is None else self.excitation[idx])


def hawkes_excitation(model: HawkesModel, session: Session, query_s: np.ndarray) -> np.ndarray:
    """S[q, j, k] = sum over j-events s < t_q in t_q's valid interval of beta_k exp(-beta_k (t_q - s)).

    query_s: forecast times in seconds since the window start. Points outside every valid
    interval get NaN (the forecast fails for them). History resets at each interval start, as
    in the likelihood.
    """
    if model.dim_names != session.dim_names:
        raise ValueError("Model and session dimensions differ.")
    query_s = np.asarray(query_s, dtype=float)
    d, k = model.n_dims, len(model.decays)
    out = np.full((len(query_s), d, k), np.nan)
    iv = np.searchsorted(session.intervals[:, 0], query_s, side="right") - 1
    inside = (iv >= 0) & (query_s < session.intervals[np.maximum(iv, 0), 1])
    for v, (lo, _) in enumerate(session.intervals):
        qm = np.flatnonzero(inside & (iv == v))
        if len(qm) == 0:
            continue
        in_v = session.interval_id == v
        q = query_s[qm] - lo
        for j in range(d):
            src = session.times[in_v & (session.dims == j)] - lo
            idx = np.searchsorted(src, q, side="left")        # strictly before t
            for kk, beta in enumerate(model.decays):
                out[qm, j, kk] = _source_states(src, q, float(beta), idx)[1]
    return out


# ============================================================ size sampler
@dataclass
class SizeSampler:
    """Empirical draws per (stream, own-queue bucket): join shares, removal fractions."""

    edges: tuple[np.ndarray, np.ndarray]     # lower bucket edges in shares, bid and ask
    values: np.ndarray                       # concatenated draws
    offset: np.ndarray                       # [8, max buckets]
    length: np.ndarray                       # [8, max buckets]

    def bucket(self, side: np.ndarray, size: np.ndarray) -> np.ndarray:
        b = np.empty(len(size), dtype=np.int64)
        for s in (0, 1):
            m = side == s
            b[m] = np.searchsorted(self.edges[s], size[m], side="right") - 1
        return np.maximum(b, 0)

    def draw(self, stream: np.ndarray, bucket: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = self.length[stream, bucket]
        pos = self.offset[stream, bucket] + np.minimum((rng.random(len(stream)) * n).astype(np.int64),
                                                        np.maximum(n - 1, 0))
        return np.where(n > 0, self.values[np.minimum(pos, len(self.values) - 1)], 0.0)

    def table(self) -> pd.DataFrame:
        """Per-cell draw count, median, and (removals) share of draws that empty the queue."""
        rows = []
        for i, name in enumerate(QR_STREAMS):
            if IS_IMPROVE[i]:
                continue
            for b, lo in enumerate(self.edges[SIDE[i]]):
                v = self.values[self.offset[i, b]: self.offset[i, b] + self.length[i, b]]
                rows.append(dict(stream=name, bucket=b, from_shares=int(lo), draws=len(v),
                                 median=float(np.median(v)) if len(v) else np.nan,
                                 empties_queue=float((v >= 1).mean()) if IS_REMOVE[i] and len(v) else np.nan))
        return pd.DataFrame(rows)


def _event_sizes(path: Path, merged: bool) -> pd.DataFrame:
    """Best-quote events of one day with the own queue just before each (row or merged event)."""
    t = pq.read_table(path, columns=["group", "qr_stream", "size", "bid_size", "ask_size"]).to_pandas()
    t = t[t.qr_stream >= 0]
    side = t.qr_stream.values % 2
    own = np.where(side == 0, t.bid_size.values, t.ask_size.values).astype(float)
    df = pd.DataFrame({"group": t.group.values, "stream": t.qr_stream.values.astype(np.int64),
                       "size": t["size"].values.astype(float), "own_pre": own})
    if merged:     # tie policy: one event per (group, stream), summed size, pre-group queue
        return df.groupby(["group", "stream"], sort=False).agg(size=("size", "sum"), own_pre=("own_pre", "first")) \
                 .reset_index()[["stream", "size", "own_pre"]].rename(columns={"own_pre": "own"})
    # raw rows: a removal sees the pre-group queue less earlier same-side removals in its group
    rem = IS_REMOVE[df.stream.values]
    key = df.group.values * 2 + SIDE[df.stream.values]
    prior = np.zeros(len(df))
    if rem.any():
        r = pd.DataFrame({"key": key[rem], "size": df["size"].values[rem]})
        prior[rem] = r.groupby("key")["size"].cumsum().values - r["size"].values
    df["own"] = np.where(rem, df.own_pre - prior, df.own_pre)
    return df[["stream", "size", "own"]]


def fit_size_sampler(event_files: Sequence[Path], edges: tuple[np.ndarray, np.ndarray], *, merged: bool,
                     max_per_cell: int = 50_000, seed: int = 0) -> SizeSampler:
    """Build draws from training-day ``events.parquet`` files (training days only)."""
    rng = np.random.default_rng(seed)
    edges = (np.asarray(edges[0], float), np.asarray(edges[1], float))
    nb = max(len(edges[0]), len(edges[1]))
    cells: dict[tuple[int, int], list[np.ndarray]] = {}
    for f in event_files:
        df = _event_sizes(Path(f), merged)
        st = df.stream.values
        side = SIDE[st]
        own = df.own.values
        b = np.empty(len(df), dtype=np.int64)
        for s in (0, 1):
            m = side == s
            b[m] = np.maximum(np.searchsorted(edges[s], np.maximum(own[m], 1), side="right") - 1, 0)
        val = np.where(IS_REMOVE[st], np.minimum(df["size"].values / np.maximum(own, 1e-9), 1.0), df["size"].values)
        val = np.where(IS_REMOVE[st] & (own <= 0), 1.0, val)
        for i in np.flatnonzero(~IS_IMPROVE):
            for bb in range(len(edges[SIDE[i]])):
                m = (st == i) & (b == bb)
                if m.any():
                    cells.setdefault((i, bb), []).append(val[m])
    values, offset, length, pos = [], np.zeros((N_STREAMS, nb), np.int64), np.zeros((N_STREAMS, nb), np.int64), 0
    for i in range(N_STREAMS):
        pooled = np.concatenate([np.concatenate(v) for (ii, _), v in cells.items() if ii == i]) \
            if any(ii == i for ii, _ in cells) else np.zeros(0)
        for bb in range(nb):
            v = np.concatenate(cells[(i, bb)]) if (i, bb) in cells else pooled     # empty cell: pool buckets
            if len(v) > max_per_cell:
                v = rng.choice(v, max_per_cell, replace=False)
            values.append(v)
            offset[i, bb], length[i, bb] = pos, len(v)
            pos += len(v)
    return SizeSampler(edges, np.concatenate(values).astype(float), offset, length)


# ============================================================ arrival models
@dataclass
class TodRates:
    """Poisson time-of-day rates for the eight best-quote streams: rate[bin, stream] (events/s)."""

    rate: np.ndarray

    def __call__(self, bid_q, ask_q, spread, tod_bin) -> np.ndarray:
        return self.rate[np.minimum(tod_bin, len(self.rate) - 1)].copy()


@dataclass
class QueueReactiveTodRates:
    """Queue-reactive x time-of-day: qr[spread group, bid bucket, ask bucket, stream] * factor[bin, stream].

    Same model as ``queue_reactive.evaluate``'s ``qr_x_tod``.
    """

    qr: np.ndarray
    factor: np.ndarray
    edges: tuple[np.ndarray, np.ndarray]

    def __call__(self, bid_q, ask_q, spread, tod_bin) -> np.ndarray:
        s = np.clip(spread, 1, 3) - 1
        b = np.maximum(np.searchsorted(self.edges[0], bid_q, side="right") - 1, 0)
        a = np.maximum(np.searchsorted(self.edges[1], ask_q, side="right") - 1, 0)
        return self.qr[s, b, a] * self.factor[np.minimum(tod_bin, len(self.factor) - 1)]


def best_quote_rates(train_coarse: qrm.QRData, bid_starts: Sequence[int], ask_starts: Sequence[int], *,
                     min_exposure_s: float = 60.0) -> tuple[TodRates, QueueReactiveTodRates]:
    """Poisson time-of-day and queue-reactive x time-of-day rates from coarse training data."""
    e, c = train_coarse.exposure_s, train_coarse.counts.astype(float)
    const = c.sum((0, 1, 2, 3)) / e.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        tod = np.nan_to_num(c.sum((1, 2, 3)) / e.sum((1, 2, 3))[:, None])
        factor = np.nan_to_num(tod / const)
    qr, _, _ = qrm.fit_rates(train_coarse, by_tod=False, min_exposure_s=min_exposure_s)
    edges = (SIZE_EDGES[list(bid_starts)].astype(float), SIZE_EDGES[list(ask_starts)].astype(float))
    return TodRates(tod), QueueReactiveTodRates(qr, factor, edges)


# ============================================================ simulation core
def _choose(lam: np.ndarray, tot: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(len(tot)) * tot
    return np.minimum((np.cumsum(lam, axis=1) < u[:, None]).sum(1), lam.shape[1] - 1)


def _apply(ev: np.ndarray, bid_q: np.ndarray, ask_q: np.ndarray, sampler: SizeSampler,
           rng: np.random.Generator) -> np.ndarray:
    """Apply one event per path to the queues (in place). Returns UP, DOWN or OPEN per path."""
    side = SIDE[ev]
    own = np.where(side == 0, bid_q, ask_q)
    x = sampler.draw(ev, sampler.bucket(side, own), rng)
    join, rem, imp = IS_JOIN[ev], IS_REMOVE[ev], IS_IMPROVE[ev]
    new_own = np.where(join, own + x, np.where(rem, own * (1.0 - np.minimum(x, 1.0)), own))
    bid_q[:] = np.where(side == 0, new_own, bid_q)
    ask_q[:] = np.where(side == 1, new_own, ask_q)
    out = np.full(len(ev), OPEN, dtype=np.int8)
    empty = rem & (x >= 1.0)
    out[(empty & (side == 1)) | (imp & (side == 0))] = UP
    out[(empty & (side == 0)) | (imp & (side == 1))] = DOWN
    return out


def _mask_improve(lam: np.ndarray, spread: np.ndarray) -> np.ndarray:
    lam[spread <= 1, :] *= ~IS_IMPROVE
    return lam


def _finish(pidx, outcome, t_end, n_points, n_paths) -> pd.DataFrame:
    n_up = np.bincount(pidx, weights=outcome == UP, minlength=n_points)
    n_down = np.bincount(pidx, weights=outcome == DOWN, minlength=n_points)
    n_open = n_paths - n_up - n_down
    done = outcome != OPEN
    t_sum = np.bincount(pidx, weights=np.where(done, t_end, 0.0), minlength=n_points)
    return pd.DataFrame({"n_up": n_up.astype(np.int64), "n_down": n_down.astype(np.int64),
                         "n_open": n_open.astype(np.int64),
                         "mean_delay_s": t_sum / np.maximum(n_up + n_down, 1)})


def simulate_rates(rate_fn: Callable, start: StartState, sampler: SizeSampler, n_paths: int,
                   rng: np.random.Generator, *, t_cap: float = 10.0, max_events: int = 1_000_000) -> pd.DataFrame:
    """Paths under intensities that are constant between events (Poisson, queue-reactive): exact
    competing-exponential sampling. rate_fn(bid_q, ask_q, spread, tod_bin) -> [n, 8]."""
    n = len(start)
    pidx = np.repeat(np.arange(n), n_paths)
    bq, aq = start.bid_size[pidx].astype(float), start.ask_size[pidx].astype(float)
    sp, tb = start.spread_ticks[pidx].astype(np.int64), start.tod_bin[pidx].astype(np.int64)
    t, outcome = np.zeros(len(pidx)), np.full(len(pidx), OPEN, dtype=np.int8)
    act = np.arange(len(pidx))
    for _ in range(max_events):
        if len(act) == 0:
            break
        b_a, a_a = bq[act], aq[act]
        lam = _mask_improve(rate_fn(b_a, a_a, sp[act], tb[act]), sp[act])
        tot = lam.sum(1)
        with np.errstate(divide="ignore"):
            t_new = t[act] + rng.exponential(1.0, len(act)) / tot
        t[act] = np.minimum(t_new, t_cap)
        live = t_new < t_cap
        res = np.full(len(act), OPEN, dtype=np.int8)
        if live.any():
            li = np.flatnonzero(live)
            ev = _choose(lam[li], tot[li], rng)
            bl, al = b_a[li], a_a[li]
            res[li] = _apply(ev, bl, al, sampler, rng)
            b_a[li], a_a[li] = bl, al
            bq[act], aq[act] = b_a, a_a
        outcome[act] = res
        act = act[live & (res == OPEN)]
    return _finish(pidx, outcome, t, n, n_paths)


def simulate_hawkes(model: HawkesModel, start: StartState, sampler: SizeSampler, n_paths: int,
                    rng: np.random.Generator, *, t_cap: float = 10.0, max_steps: int = 1_000_000) -> pd.DataFrame:
    """Paths under a Hawkes model started from the observed excitation (Ogata thinning).

    Between events the excitation only decays and the baseline is fixed (one time-of-day bin per
    path), so the current total intensity bounds the intensity until the next event.
    """
    if tuple(s.split(":", 1)[-1] for s in model.dim_names) != QR_STREAMS:
        raise ValueError("Hawkes dimensions must be one instrument's eight best-quote streams in QR_STREAMS order.")
    if start.excitation is None:
        raise ValueError("Hawkes simulation needs the observed excitation at each start point.")
    d, k = model.n_dims, len(model.decays)
    amat = model.alpha.reshape(d, d * k)                    # target i x (source j, decay k)
    beta = np.tile(model.decays, d)                          # beta of flattened (j, k)
    n = len(start)
    pidx = np.repeat(np.arange(n), n_paths)
    bq, aq = start.bid_size[pidx].astype(float), start.ask_size[pidx].astype(float)
    sp = start.spread_ticks[pidx].astype(np.int64)
    mu = model.mu[:, np.minimum(start.tod_bin, model.n_bins - 1)].T[pidx]          # [P, D]
    s_state = start.excitation.reshape(n, d * k)[pidx].copy()
    t, outcome = np.zeros(len(pidx)), np.full(len(pidx), OPEN, dtype=np.int8)
    act = np.arange(len(pidx))
    for _ in range(max_steps):
        if len(act) == 0:
            break
        s_a, sp_a = s_state[act], sp[act]
        lam = _mask_improve(mu[act] + s_a @ amat.T, sp_a)
        bound = lam.sum(1)
        with np.errstate(divide="ignore"):
            dt = rng.exponential(1.0, len(act)) / bound
        t_new = t[act] + dt
        t[act] = np.minimum(t_new, t_cap)
        live = t_new < t_cap
        s_a = s_a * np.exp(-np.outer(np.where(live, dt, 0.0), beta))
        lam = _mask_improve(mu[act] + s_a @ amat.T, sp_a)
        tot = lam.sum(1)
        acc = live & (rng.random(len(act)) * bound < tot)
        res = np.full(len(act), OPEN, dtype=np.int8)
        if acc.any():
            ai = np.flatnonzero(acc)
            ev = _choose(lam[ai], tot[ai], rng)
            cols = ev[:, None] * k + np.arange(k)[None, :]
            s_a[ai[:, None], cols] += model.decays[None, :]
            b_a, a_a = bq[act[ai]], aq[act[ai]]
            res[ai] = _apply(ev, b_a, a_a, sampler, rng)
            bq[act[ai]], aq[act[ai]] = b_a, a_a
        s_state[act] = s_a
        outcome[act] = res
        act = act[live & (res == OPEN)]
    return _finish(pidx, outcome, t, n, n_paths)


# ============================================================ driver
def probability(sim: pd.DataFrame) -> np.ndarray:
    """p = (n_up + 0.5 n_open + 0.5) / (N + 1)."""
    n = sim.n_up + sim.n_down + sim.n_open
    return ((sim.n_up + 0.5 * sim.n_open + 0.5) / (n + 1)).to_numpy()


def _run_chunk(kind, model, start, sampler, n_paths, seed_seq, t_cap):
    rng = np.random.default_rng(seed_seq)
    if kind == "hawkes":
        return simulate_hawkes(model, start, sampler, n_paths, rng, t_cap=t_cap)
    return simulate_rates(model, start, sampler, n_paths, rng, t_cap=t_cap)


def forecast(kind: str, model, start: StartState, sampler: SizeSampler, *, n_paths: int, seed: int,
             chunk_points: int = 250, n_jobs: int = 1, t_cap: float = 10.0) -> pd.DataFrame:
    """Simulate every start point; returns n_up, n_down, n_open, mean_delay_s, p_up, status.

    kind: "rates" (model is a rate function) or "hawkes" (model is a HawkesModel).
    Points with a non-finite start state are not simulated and get status "failed".
    """
    ok = np.isfinite(start.bid_size) & (start.bid_size > 0) & (start.ask_size > 0) & (start.spread_ticks >= 1)
    if kind == "hawkes":
        ok &= np.isfinite(start.excitation).all(axis=(1, 2))
    idx = np.flatnonzero(ok)
    chunks = [idx[i:i + chunk_points] for i in range(0, len(idx), chunk_points)]
    seeds = np.random.SeedSequence(seed).spawn(len(chunks))
    args = [(kind, model, start.take(c), sampler, n_paths, s, t_cap) for c, s in zip(chunks, seeds)]
    if n_jobs == 1:
        parts = [_run_chunk(*a) for a in args]
    else:
        from joblib import Parallel, delayed
        parts = Parallel(n_jobs=n_jobs)(delayed(_run_chunk)(*a) for a in args)
    out = pd.DataFrame({"n_up": 0, "n_down": 0, "n_open": 0, "mean_delay_s": np.nan}, index=np.arange(len(start)))
    if parts:
        out.iloc[idx] = pd.concat(parts, ignore_index=True).to_numpy()
    out = out.astype({"n_up": np.int64, "n_down": np.int64, "n_open": np.int64, "mean_delay_s": float})
    out["p_up"] = np.where(ok, probability(out), np.nan)
    out["status"] = np.where(ok, "ok", "failed")
    return out
