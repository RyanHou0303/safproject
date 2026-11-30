"""Multivariate Hawkes process with sum-of-exponentials kernels and a time-of-day baseline.

Model
=====
Dimensions are (instrument, stream) pairs, e.g. ``SPY:bid_join``. For dimension i,

    lambda_i(t) = mu[i, b(t)] + sum_j sum_k alpha[i, j, k] * beta_k * sum_{s in N_j, s < t} exp(-beta_k (t - s))

* ``mu[i, b]``: baseline in events per second, piecewise constant over time-of-day bins
  (``bin_seconds`` from the analysis-window start).
* ``beta_k``: fixed decay rates in 1/second (``decays``); a model uses one decay set for all pairs.
  Decay sets are chosen on validation data, never fitted on training data.
* ``alpha[i, j, k]``: kernel normalization is the integral, so alpha[i, j, k] is the expected number of
  i-events directly triggered by one j-event through decay k. ``alpha.sum(-1)`` is the branching
  matrix; its spectral radius below 1 is the stationarity condition.
* Excitation is strictly causal: an event excites only events at strictly later times, so events of
  different streams sharing a timestamp (one exchange group) do not excite each other.

Observation
===========
A ``Session`` is one trading day: the merged events of one or more instruments and the valid
observation intervals (intersected across instruments). History resets at the start of each valid
interval; the compensator integrates over valid time only. Events are kept on (start, end] of an
interval; an event at the end is the group that invalidated the quote.

Fitting
=======
With decays fixed, lambda is linear in (mu, alpha), so the log-likelihood is concave and separates by
target dimension: each dimension i is a bounded concave problem in mu[i, :] and alpha[i, :, :].
``collect`` streams sessions once and keeps, per target dimension and session, at most
``max_events_per_dim // n_sessions`` events (uniform, weight = kept/total inverse), with their
excitation features for every decay in a union grid. The compensator term is exact. ``fit`` then
solves each dimension with a few EM steps and L-BFGS-B on a scaled parametrization. Stratified
subsampling of the event term is unbiased for the log-likelihood and its gradient; set
``max_events_per_dim=None`` to use every event.

Evaluation
==========
``score`` computes the exact held-out log-likelihood (event term and compensator) and time-rescaled
inter-event residuals, which are i.i.d. Exp(1) under a correct model. A Poisson time-of-day model is
the special case alpha = 0 (``poisson_tod``), so its log-likelihood is directly comparable.

Numerics: the excitation sum is computed in the log domain with ``np.logaddexp.accumulate``, which is
exact up to rounding for any gap length.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

from saf.data.event_log import SELECTIONS, load_hawkes_events

NS = 1_000_000_000


# =============================================================== sessions
@dataclass
class Session:
    """One observation day: merged events of all instruments, in time order."""

    name: str
    times: np.ndarray                 # float64 seconds since the window start, non-decreasing
    dims: np.ndarray                  # int16 dimension index into dim_names
    intervals: np.ndarray             # [m, 2] float64 valid [start, end) in seconds since window start
    dim_names: tuple[str, ...]
    window_start_ns: int
    sizes: np.ndarray | None = None   # int64 shares per event (summed over merged ties)
    interval_id: np.ndarray = field(init=False)

    def __post_init__(self):
        self.times = np.asarray(self.times, dtype=np.float64)
        self.dims = np.asarray(self.dims, dtype=np.int16)
        self.intervals = np.asarray(self.intervals, dtype=np.float64).reshape(-1, 2)
        if len(self.times) and np.any(np.diff(self.times) < 0):
            raise ValueError("Session times must be non-decreasing.")
        iv = np.searchsorted(self.intervals[:, 0], self.times, side="left") - 1
        ok = (iv >= 0) & (self.times <= self.intervals[np.maximum(iv, 0), 1])
        if not ok.all():
            raise ValueError("Every event must lie in (start, end] of a valid interval.")
        self.interval_id = iv.astype(np.int32)

    @property
    def n_dims(self) -> int:
        return len(self.dim_names)

    @property
    def valid_seconds(self) -> float:
        return float((self.intervals[:, 1] - self.intervals[:, 0]).sum())

    def counts(self) -> np.ndarray:
        return np.bincount(self.dims, minlength=self.n_dims)


def intersect_intervals(sets: Sequence[np.ndarray]) -> np.ndarray:
    """Intersection of several sorted, disjoint [start, end) interval lists."""
    out = np.asarray(sets[0], dtype=np.float64).reshape(-1, 2)
    for other in sets[1:]:
        other = np.asarray(other, dtype=np.float64).reshape(-1, 2)
        res, i, j = [], 0, 0
        while i < len(out) and j < len(other):
            lo, hi = max(out[i, 0], other[j, 0]), min(out[i, 1], other[j, 1])
            if lo < hi:
                res.append((lo, hi))
            if out[i, 1] < other[j, 1]:
                i += 1
            else:
                j += 1
        out = np.array(res, dtype=np.float64).reshape(-1, 2)
    return out


def load_session(day_dirs: Mapping[str, Path], selection: str = "best",
                 streams: Sequence[str] | None = None, name: str | None = None) -> Session:
    """Build a session from processed day directories, one per instrument.

    day_dirs: {instrument: directory with events.parquet and events_meta.json}, all for one date.
    selection: "best" (eight best-quote streams) or "all" (six all-level streams).
    streams: optional subset of the selection's stream names, in the order wanted.
    Dimensions are ``f"{instrument}:{stream}"``, instrument-major. Valid intervals are intersected
    across instruments; events outside the joint intervals are dropped.
    """
    names = SELECTIONS[selection][1]
    streams = tuple(streams) if streams is not None else tuple(names)
    unknown = set(streams) - set(names)
    if unknown:
        raise ValueError(f"streams {sorted(unknown)} are not in selection {selection!r}")
    code_to_pos = np.full(len(names), -1, dtype=np.int16)
    for p, s in enumerate(streams):
        code_to_pos[names.index(s)] = p

    parts, ivs, start = [], [], None
    for inst_i, (inst, d) in enumerate(day_dirs.items()):
        h = load_hawkes_events(Path(d), selection)
        meta = json.loads((Path(d) / "events_meta.json").read_text())
        w0 = int(meta["window_ns"][0])
        if start is None:
            start = w0
        elif w0 != start:
            raise ValueError("Instruments must share the analysis window.")
        pos = code_to_pos[h["code"].astype(np.int64)]
        keep = pos >= 0
        parts.append((h["ts_recv"][keep].astype(np.int64), (inst_i * len(streams) + pos[keep]).astype(np.int16),
                      h["size"][keep].astype(np.int64)))
        del h
        ivs.append((np.asarray(meta["valid_intervals_ns"], dtype=np.int64).reshape(-1, 2) - w0) / NS)

    if len(parts) == 1:                                      # one instrument: already in time order
        t_ns, dims, sizes = parts[0]
        del parts
        times = (t_ns - start) / NS
        del t_ns
    else:
        t_ns = np.concatenate([p[0] for p in parts])
        dims = np.concatenate([p[1] for p in parts])
        sizes = np.concatenate([p[2] for p in parts])
        del parts
        order = np.argsort(t_ns, kind="stable")              # stable: instrument order within a tie
        times = (t_ns[order] - start) / NS
        del t_ns
        dims, sizes = dims[order], sizes[order]
    intervals = intersect_intervals(ivs)
    iv = np.searchsorted(intervals[:, 0], times, side="left") - 1
    inside = (iv >= 0) & (times <= intervals[np.maximum(iv, 0), 1]) if len(intervals) else np.zeros(len(times), bool)
    dim_names = tuple(f"{inst}:{s}" for inst in day_dirs for s in streams)
    return Session(name or "", times[inside], dims[inside], intervals, dim_names, start, sizes[inside])


# ============================================================ excitation core
def _source_states(src: np.ndarray, query: np.ndarray, beta: float, idx: np.ndarray | None = None):
    """For sorted source times and arbitrary query times (same clock, one interval):
    (number of sources strictly before each query, R = sum_{s < q} beta exp(-beta (q - s)))."""
    if idx is None:
        idx = np.searchsorted(src, query, side="left")
    r = np.zeros(len(query))
    if len(src) == 0:
        return idx, r
    acc = np.logaddexp.accumulate(beta * src)               # log sum_{l <= m} exp(beta s_l)
    has = idx > 0
    r[has] = beta * np.exp(acc[idx[has] - 1] - beta * query[has])
    return idx, r


def _iter_states(session: Session, decays: np.ndarray, query: np.ndarray):
    """Yield (j, k, count_before[q], R[q]) for each source dimension j and decay k at the query events.

    query: integer indices into the session's events. History resets at every valid interval.
    One decay at a time keeps memory at a few arrays of len(query).
    """
    qt, qiv = session.times[query], session.interval_id[query]
    for j in range(session.n_dims):
        src_all = session.dims == j
        per_iv = []
        cnt = np.zeros(len(query))
        for v, (lo, _) in enumerate(session.intervals):
            qm = np.flatnonzero(qiv == v)
            if len(qm) == 0:
                continue
            src = session.times[src_all & (session.interval_id == v)] - lo
            q = qt[qm] - lo
            idx = np.searchsorted(src, q, side="left")
            cnt[qm] = idx
            per_iv.append((qm, src, q, idx))
        del src_all
        for k, beta in enumerate(decays):
            r = np.zeros(len(query))
            for qm, src, q, idx in per_iv:
                r[qm] = _source_states(src, q, float(beta), idx)[1]
            yield j, k, cnt, r


def _source_compensator(session: Session, decays: np.ndarray, per_interval: bool = False) -> np.ndarray:
    """sum over source events of (1 - exp(-beta_k (end - s))): [D, K], or [m, D, K] per interval."""
    out = np.zeros((len(session.intervals), session.n_dims, len(decays)))
    if len(session.times):
        rem = session.intervals[session.interval_id, 1] - session.times
        for k, beta in enumerate(decays):
            g = -np.expm1(-beta * rem)
            np.add.at(out[:, :, k], (session.interval_id, session.dims), g)
    return out if per_interval else out.sum(0)


def bin_exposure(intervals: np.ndarray, bin_seconds: float, n_bins: int) -> np.ndarray:
    """Valid seconds per time-of-day bin."""
    out = np.zeros(n_bins)
    for lo, hi in np.asarray(intervals).reshape(-1, 2):
        b = int(lo // bin_seconds)
        while lo < hi and b < n_bins:
            edge = min(hi, (b + 1) * bin_seconds)
            out[b] += edge - lo
            lo, b = edge, b + 1
        if lo < hi:
            raise ValueError("Interval extends past the last time-of-day bin.")
    return out


def _bins(session: Session, bin_seconds: float, n_bins: int, idx: np.ndarray | None = None) -> np.ndarray:
    t = session.times if idx is None else session.times[idx]
    # an event exactly at a bin edge closes the previous bin's dwell; it belongs to the earlier bin
    b = np.ceil(t / bin_seconds).astype(np.int64) - 1
    return np.clip(b, 0, n_bins - 1)


# ================================================================== model
@dataclass
class HawkesModel:
    dim_names: tuple[str, ...]
    decays: np.ndarray            # [K] 1/s
    mu: np.ndarray                # [D, B] events/s
    alpha: np.ndarray             # [D, D, K] target i, source j, decay k
    bin_seconds: float

    @property
    def n_dims(self) -> int:
        return len(self.dim_names)

    @property
    def n_bins(self) -> int:
        return self.mu.shape[1]

    def branching_matrix(self) -> np.ndarray:
        return self.alpha.sum(-1)

    def spectral_radius(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.branching_matrix()))))

    def to_dict(self) -> dict:
        return dict(dim_names=list(self.dim_names), decays=self.decays.tolist(), mu=self.mu.tolist(),
                    alpha=self.alpha.tolist(), bin_seconds=self.bin_seconds,
                    kernel="phi_ij(t) = sum_k alpha_ijk beta_k exp(-beta_k t); alpha = integral (branching)",
                    units=dict(mu="events/s", decays="1/s", alpha="events per source event"))

    @classmethod
    def from_dict(cls, d: dict) -> HawkesModel:
        return cls(tuple(d["dim_names"]), np.asarray(d["decays"], float), np.asarray(d["mu"], float),
                   np.asarray(d["alpha"], float), float(d["bin_seconds"]))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: Path) -> HawkesModel:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def kernel_table(self) -> pd.DataFrame:
        """Long table: target, source, decay, alpha, plus the total branching ratio per pair."""
        rows = []
        for i, ti in enumerate(self.dim_names):
            for j, sj in enumerate(self.dim_names):
                for k, b in enumerate(self.decays):
                    rows.append(dict(target=ti, source=sj, decay_per_s=b, timescale_s=1 / b,
                                     alpha=self.alpha[i, j, k]))
        return pd.DataFrame(rows)


def poisson_tod(counts_db: np.ndarray, exposure_b: np.ndarray, dim_names, bin_seconds, decays=(1.0,)) -> HawkesModel:
    """The alpha = 0 special case: mu = count / exposure per (dimension, bin)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.nan_to_num(counts_db / exposure_b[None, :])
    d = len(dim_names)
    return HawkesModel(tuple(dim_names), np.asarray(decays, float), mu, np.zeros((d, d, len(decays))), bin_seconds)


# ================================================================ training
@dataclass
class TrainingSet:
    """Sampled event-term features plus exact compensator statistics, summed over sessions."""

    dim_names: tuple[str, ...]
    decays: np.ndarray            # union grid [K]
    bin_seconds: float
    n_bins: int
    dims: np.ndarray              # [n] target dimension of each sampled event
    bins: np.ndarray              # [n] time-of-day bin
    weights: np.ndarray           # [n] inverse sampling probability
    features: np.ndarray          # [n, D, K] float32 excitation R_jk at the event
    exposure: np.ndarray          # [B] valid seconds per bin
    compensator: np.ndarray       # [D, K] sum over source events of (1 - exp(-beta (end - s)))
    counts: np.ndarray            # [D, B] all events (not just the sample)
    sessions: list[str]

    @property
    def valid_seconds(self) -> float:
        return float(self.exposure.sum())


def _session_features(session: Session, decays: np.ndarray, bin_seconds: float, n_bins: int,
                      cap: int | None, rng: np.random.Generator):
    d = session.n_dims
    picks, weights = [], []
    for i in range(d):
        idx = np.flatnonzero(session.dims == i)
        if cap is not None and len(idx) > cap:
            sel = np.sort(rng.choice(len(idx), size=cap, replace=False))
            picks.append(idx[sel])
            weights.append(np.full(cap, len(idx) / cap))
        else:
            picks.append(idx)
            weights.append(np.ones(len(idx)))
    query = np.concatenate(picks)
    w = np.concatenate(weights)
    order = np.argsort(query, kind="stable")
    query, w = query[order], w[order]
    feats = np.zeros((len(query), d, len(decays)), dtype=np.float32)
    for j, k, _, r in _iter_states(session, decays, query):
        feats[:, j, k] = r
    counts = np.zeros((d, n_bins), dtype=np.int64)
    np.add.at(counts, (session.dims, _bins(session, bin_seconds, n_bins)), 1)
    return dict(dims=session.dims[query], bins=_bins(session, bin_seconds, n_bins, query).astype(np.int16),
                weights=w, features=feats, exposure=bin_exposure(session.intervals, bin_seconds, n_bins),
                compensator=_source_compensator(session, decays), counts=counts)


def collect(sessions: Iterable[Session] | Iterable[Callable[[], Session]], decays: Sequence[float], *,
            bin_seconds: float = 900, n_bins: int = 24, max_events_per_dim: int | None = 1_000_000,
            n_sessions: int | None = None, seed: int = 0, progress: Callable[[str], None] | None = None) -> TrainingSet:
    """Stream training sessions once and build a TrainingSet for every decay in ``decays``.

    sessions: Session objects or zero-argument loaders (so only one day is in memory at a time).
    max_events_per_dim: event-term sample size per target dimension over all sessions
    (stratified: an equal cap per session); None keeps every event.
    """
    sessions = list(sessions)
    n_sessions = n_sessions or len(sessions)
    cap = None if max_events_per_dim is None else max(1, max_events_per_dim // n_sessions)
    rng = np.random.default_rng(seed)
    decays = np.asarray(sorted(set(map(float, decays)), reverse=True))
    parts, names, dim_names = [], [], None
    for s in sessions:
        s = s() if callable(s) else s
        if dim_names is None:
            dim_names = s.dim_names
        elif s.dim_names != dim_names:
            raise ValueError("All sessions must have the same dimensions.")
        parts.append(_session_features(s, decays, bin_seconds, n_bins, cap, rng))
        names.append(s.name)
        if progress:
            progress(f"{s.name}: {len(s.times):,} events, {len(parts[-1]['dims']):,} sampled")
    cat = lambda k: np.concatenate([p[k] for p in parts])
    tot = lambda k: sum(p[k] for p in parts)
    return TrainingSet(dim_names, decays, float(bin_seconds), n_bins, cat("dims"), cat("bins"), cat("weights"),
                       cat("features"), tot("exposure"), tot("compensator"), tot("counts"), names)


@dataclass
class DimFit:
    dim: str
    converged: bool
    iterations: int
    message: str
    loglik_per_s: float           # estimated training log-likelihood per valid second (this dimension)
    kkt_violation: float          # max scaled gradient violation of the bound-constrained optimum
    endogenous_share: float       # share of expected events attributed to excitation
    n_sampled: int
    n_events: int


def _fit_dim(x_bin, feats, w, exposure, comp, n_events, *, em_iter=50, maxiter=3000, tol=1e-10, kkt_tol=1e-6):
    """Maximize sum w log(mu[b] + F a) - mu.T - a.G over mu, a >= 0 for one target dimension."""
    nb, p = len(exposure), feats.shape[1]
    c = np.concatenate([exposure, comp])
    free = c > 0
    n_w = float(w.sum())
    if n_w == 0:
        return np.zeros(nb), np.zeros(p), dict(converged=True, iterations=0, message="no events", kkt=0.0, ll=0.0)
    scale = np.where(free, n_w / np.where(free, c, 1.0), 0.0)     # theta = u * scale; c.theta = n_w * sum(u)

    def unpack(u):
        th = u * scale
        return th[:nb], th[nb:]

    def lam_of(u):
        mu, a = unpack(u)
        return mu[x_bin] + feats @ a

    def neg(u):
        lam = lam_of(u)
        if np.any(lam <= 0):
            return np.inf, np.zeros_like(u)
        ratio = w / lam
        g_mu = np.bincount(x_bin, weights=ratio, minlength=nb)
        g_a = feats.T @ ratio
        g = np.concatenate([g_mu, g_a]) * scale - n_w * free         # d/du of loglik
        f = float(w @ np.log(lam)) - n_w * float(u[free].sum())
        return -f / n_w, -g / n_w

    # start: baseline explains half of each bin's events, excitation shares the rest
    nb_events = np.bincount(x_bin, weights=w, minlength=nb)
    u = np.concatenate([0.5 * nb_events / n_w, np.full(p, 0.5 / max(free[nb:].sum(), 1))]) * free
    u[:nb][(nb_events == 0) & free[:nb]] = 1e-6
    for _ in range(em_iter):                                         # EM: monotone, keeps u feasible
        lam = lam_of(u)
        ratio = w / lam
        g = np.concatenate([np.bincount(x_bin, weights=ratio, minlength=nb), feats.T @ ratio]) * scale
        u = np.where(free, u * g / n_w, 0.0)
    bounds = [(0, None) if f else (0, 0) for f in free]
    res = optimize.minimize(neg, u, jac=True, method="L-BFGS-B", bounds=bounds,
                            options=dict(maxiter=maxiter, ftol=tol, gtol=1e-9, maxcor=30))
    u, newton_it = _projected_newton(res.x, neg, x_bin, feats, w, scale, free, n_w, nb, kkt_tol=kkt_tol)
    f, g = neg(u)
    kkt = _kkt(u, -g, free)
    mu, a = unpack(u)
    info = dict(converged=kkt < kkt_tol, iterations=int(res.nit) + newton_it,
                message=f"{res.message}; projected Newton {newton_it} it", kkt=kkt, ll=-float(f) * n_w,
                endo=float(u[nb:].sum() / max(u.sum(), 1e-300)))
    return mu, a, info


def _kkt(u, g, free):
    """Max violation of the bound-constrained optimality conditions (g = ascent gradient, scaled units)."""
    if not free.any():
        return 0.0
    return float(np.max(np.where(u > 1e-12, np.abs(g), np.maximum(g, 0.0))[free]))


def _projected_newton(u, neg, x_bin, feats, w, scale, free, n_w, nb, *, kkt_tol=1e-6, max_iter=60):
    """Polish a bound-constrained concave maximum with projected Newton steps (Bertsekas 1982).

    Variables at zero whose gradient points outward stay fixed; the rest take a Newton step on the
    exact Hessian with a backtracking line search that projects onto u >= 0.
    """
    p = feats.shape[1]
    for it in range(max_iter):
        f, g = neg(u)
        g = -g
        if _kkt(u, g, free) < kkt_tol:
            return u, it
        mu, a = (u * scale)[:nb], (u * scale)[nb:]
        lam = mu[x_bin] + feats @ a
        d = w / lam**2 / n_w
        # negative Hessian of loglik/n_w in theta, then scaled to u
        h = np.empty((nb + p, nb + p))
        h[:nb, :nb] = np.diag(np.bincount(x_bin, weights=d, minlength=nb))
        fd = feats * d[:, None]
        h[nb:, nb:] = feats.T @ fd
        h_ma = np.zeros((nb, p))
        np.add.at(h_ma, x_bin, fd)
        h[:nb, nb:], h[nb:, :nb] = h_ma, h_ma.T
        h *= np.outer(scale, scale)
        act = ~free | ((u <= 1e-12) & (g <= 0))
        fr = np.flatnonzero(~act)
        if len(fr) == 0:
            return u, it
        hf = h[np.ix_(fr, fr)]
        try:
            step = np.linalg.solve(hf + 1e-12 * np.trace(hf) / len(fr) * np.eye(len(fr)), g[fr])
        except np.linalg.LinAlgError:
            return u, it
        t, improved = 1.0, False
        for _ in range(40):
            cand = u.copy()
            cand[fr] = np.maximum(u[fr] + t * step, 0.0)
            fc, _ = neg(cand)
            if fc <= f - 1e-4 * float(g[fr] @ (cand[fr] - u[fr])):        # Armijo on the projected step
                u, improved = cand, True
                break
            t *= 0.5
        if not improved:
            return u, it
    return u, max_iter


def fit(train: TrainingSet, decays: Sequence[float] | None = None, **opts) -> tuple[HawkesModel, pd.DataFrame]:
    """Fit mu and alpha for the given decays (a subset of the training grid; default all)."""
    grid = train.decays
    decays = grid if decays is None else np.asarray(sorted(map(float, decays), reverse=True))
    cols = [int(np.flatnonzero(np.isclose(grid, b))[0]) if np.isclose(grid, b).any() else -1 for b in decays]
    if min(cols) < 0:
        raise ValueError(f"decays {list(decays)} are not all in the training grid {list(grid)}")
    d, nb, k = len(train.dim_names), train.n_bins, len(decays)
    mu, alpha, rows = np.zeros((d, nb)), np.zeros((d, d, k)), []
    comp = train.compensator[:, cols].reshape(-1)
    for i in range(d):
        m = train.dims == i
        feats = train.features[m][:, :, cols].reshape(m.sum(), d * k).astype(np.float64)
        mu[i], a, info = _fit_dim(train.bins[m].astype(np.int64), feats, train.weights[m], train.exposure, comp,
                                  int(train.counts[i].sum()), **opts)
        alpha[i] = a.reshape(d, k)
        rows.append(DimFit(train.dim_names[i], info["converged"], info["iterations"], info["message"],
                           info["ll"] / train.valid_seconds, info["kkt"], info.get("endo", 0.0),
                           int(m.sum()), int(train.counts[i].sum())).__dict__)
    model = HawkesModel(train.dim_names, np.asarray(decays), mu, alpha, train.bin_seconds)
    return model, pd.DataFrame(rows).set_index("dim")


def standard_errors(model: HawkesModel, train: TrainingSet) -> np.ndarray:
    """Approximate SEs of alpha [D, D, K] from the weighted observed information on free parameters.

    Parameters at the zero bound get NaN. Uses the sampled event term, so it is an approximation.
    """
    grid = train.decays
    cols = [int(np.flatnonzero(np.isclose(grid, b))[0]) for b in model.decays]
    d, nb, k = model.n_dims, model.n_bins, len(model.decays)
    se = np.full((d, d, k), np.nan)
    for i in range(d):
        m = train.dims == i
        f = train.features[m][:, :, cols].reshape(m.sum(), d * k).astype(np.float64)
        b = train.bins[m].astype(np.int64)
        x = np.concatenate([np.eye(nb)[b], f], axis=1)
        th = np.concatenate([model.mu[i], model.alpha[i].reshape(-1)])
        lam = x @ th
        on = th > 1e-12
        xw = x[:, on] * (np.sqrt(train.weights[m]) / lam)[:, None]
        info = xw.T @ xw
        try:
            cov = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            continue
        full = np.full(len(th), np.nan)
        full[on] = np.sqrt(np.maximum(np.diag(cov), 0))
        se[i] = full[nb:].reshape(d, k)
    return se


# ============================================================== evaluation
def _baseline_integral(mu: np.ndarray, session: Session, bin_seconds: float, idx: np.ndarray) -> np.ndarray:
    """integral of mu[dims[idx], b(t)] over valid time up to each event."""
    nb = mu.shape[1]
    edges = np.arange(0, nb + 1) * bin_seconds
    pts = np.unique(np.concatenate([edges, session.intervals.reshape(-1)]))
    mids = (pts[:-1] + pts[1:]) / 2
    seg_b = np.clip(np.floor(mids / bin_seconds).astype(np.int64), 0, nb - 1)
    iv = np.searchsorted(session.intervals[:, 0], mids, side="right") - 1
    valid = (iv >= 0) & (mids < session.intervals[np.maximum(iv, 0), 1])
    seg_len = np.diff(pts) * valid
    cum = np.vstack([np.zeros(mu.shape[0]), np.cumsum(mu[:, seg_b] * seg_len, axis=1).T])   # [n_pts, D]
    t = session.times[idx]
    dims = session.dims[idx]
    s = np.clip(np.searchsorted(pts, t, side="right") - 1, 0, len(pts) - 2)
    part = np.where(valid[s], t - pts[s], 0.0)
    return cum[s, dims] + mu[dims, seg_b[s]] * part


def score(models: Mapping[str, HawkesModel], session: Session, *, residuals: bool = False) -> dict:
    """Exact log-likelihood of each model on one session, and optionally rescaled residuals.

    Returns {"loglik": DataFrame[dim x model] (nats), "events": [D], "valid_seconds",
             "residuals": {model: {dim: array}} if requested}.
    The excitation is evaluated once on the union of all models' decays.
    """
    names = session.dim_names
    for m in models.values():
        if m.dim_names != names:
            raise ValueError("Model and session dimensions differ.")
    grid = np.asarray(sorted({float(b) for m in models.values() for b in m.decays}, reverse=True))
    n = len(session.times)
    query = np.arange(n)
    dims = session.dims.astype(np.int64)
    lam, comp_exc = {}, {}
    maps = {}
    for key, m in models.items():
        b = _bins(session, m.bin_seconds, m.n_bins)
        lam[key] = m.mu[dims, b].copy()
        comp_exc[key] = np.zeros(n) if residuals else None
        maps[key] = [int(np.flatnonzero(np.isclose(grid, x))[0]) for x in m.decays]
    exc_models = [k for k, m in models.items() if np.any(m.alpha > 0)]
    if exc_models and n:
        for j, g, cnt, r in _iter_states(session, grid, query):
            for key in exc_models:
                m = models[key]
                if g not in maps[key]:
                    continue
                kk = maps[key].index(g)
                col = m.alpha[:, j, kk]
                if not col.any():
                    continue
                a = col[dims]
                lam[key] += a * r
                if residuals:
                    comp_exc[key] += a * (cnt - r / grid[g])
    counts = session.counts()
    out = {}
    g_iv = _source_compensator(session, grid, per_interval=True) if (residuals and exc_models) else None
    g_tot = _source_compensator(session, grid)
    for key, m in models.items():
        expo = bin_exposure(session.intervals, m.bin_seconds, m.n_bins)
        comp_total = m.mu @ expo + np.einsum("ijk,jk->i", m.alpha, g_tot[:, maps[key]])
        with np.errstate(divide="ignore"):
            loglam = np.log(lam[key])
        ev_term = np.bincount(dims, weights=loglam, minlength=len(names)) if n else np.zeros(len(names))
        out[key] = ev_term - comp_total
    result = dict(loglik=pd.DataFrame(out, index=list(names)), events=counts, valid_seconds=session.valid_seconds)
    if residuals:
        res = {}
        for key, m in models.items():
            big = _baseline_integral(m.mu, session, m.bin_seconds, query) + comp_exc[key]
            if key in exc_models:
                # excitation compensated in earlier intervals of the session
                prior = np.cumsum(np.einsum("ijk,vjk->vi", m.alpha, g_iv[:, :, maps[key]]), axis=0)
                prior = np.vstack([np.zeros(len(names)), prior])[:-1]
                big = big + prior[session.interval_id, dims]
            res[key] = {nm: np.diff(big[dims == i], prepend=0.0) for i, nm in enumerate(names)}
        result["residuals"] = res
    return result


def evaluate(models: Mapping[str, HawkesModel], sessions: Iterable[Session] | Iterable[Callable[[], Session]],
             *, residual_sample: int = 0, seed: int = 0, progress=None) -> dict:
    """Held-out log-likelihood per valid second by dimension and model, summed over sessions.

    residual_sample > 0 keeps up to that many rescaled residuals per (model, dimension, session)
    for diagnostics. Returns {"loglik_per_s": DataFrame, "by_session": DataFrame, "residuals": {...}}.
    """
    rng = np.random.default_rng(seed)
    total, secs, events, rows = None, 0.0, None, []
    resid: dict[str, dict[str, list]] = {}
    for s in sessions:
        s = s() if callable(s) else s
        r = score(models, s, residuals=residual_sample > 0)
        ll = r["loglik"]
        total = ll if total is None else total + ll
        events = r["events"] if events is None else events + r["events"]
        secs += r["valid_seconds"]
        rows.append(pd.DataFrame({"session": s.name, **{k: ll[k] / r["valid_seconds"] for k in models}},
                                 index=ll.index).rename_axis("dim").reset_index())
        if residual_sample:
            for key, per_dim in r["residuals"].items():
                for dname, x in per_dim.items():
                    if len(x) > residual_sample:
                        x = x[np.sort(rng.choice(len(x), residual_sample, replace=False))]
                    resid.setdefault(key, {}).setdefault(dname, []).append(x)
        if progress:
            progress(f"{s.name}: {len(s.times):,} events scored")
    per_s = total / secs
    per_s["events"] = events
    return dict(loglik_per_s=per_s, by_session=pd.concat(rows, ignore_index=True), valid_seconds=secs,
                residuals={k: {d: np.concatenate(v) for d, v in dd.items()} for k, dd in resid.items()})


def residual_table(residuals: Mapping[str, Mapping[str, np.ndarray]]) -> pd.DataFrame:
    """Time-rescaling diagnostics: residuals should be i.i.d. Exp(1)."""
    rows = []
    for key, per_dim in residuals.items():
        for d, x in per_dim.items():
            x = x[np.isfinite(x)]
            if len(x) < 3:
                continue
            ks = stats.kstest(x, "expon")
            rows.append(dict(model=key, dim=d, n=len(x), mean=x.mean(), var=x.var(), ks=ks.statistic,
                             lag1_autocorr=np.corrcoef(x[:-1], x[1:])[0, 1]))
    return pd.DataFrame(rows).set_index(["model", "dim"])


# ============================================================== simulation
def simulate(model: HawkesModel, t_end: float, rng: np.random.Generator, *, t_start: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Ogata thinning on one interval [t_start, t_end) with empty history. Returns (times, dims).

    Between events the excitation only decays, so mu_max + current excitation bounds the intensity.
    """
    d, beta = model.n_dims, model.decays
    mu_max = model.mu.max(axis=1)
    state = np.zeros((d, len(beta)))        # S[j, k] = sum_{s} beta_k exp(-beta_k (t - s)) over j-events
    t, times, dims = t_start, [], []
    while True:
        exc = np.einsum("ijk,jk->i", model.alpha, state)
        bound = mu_max.sum() + exc.sum()
        w = rng.exponential(1.0 / bound)
        t_new = t + w
        if t_new >= t_end:
            break
        state *= np.exp(-beta * w)[None, :]
        t = t_new
        b = min(int(t // model.bin_seconds), model.n_bins - 1)
        lam = model.mu[:, b] + np.einsum("ijk,jk->i", model.alpha, state)
        u = rng.uniform() * bound
        if u < lam.sum():
            i = int(np.searchsorted(np.cumsum(lam), u, side="right"))
            i = min(i, d - 1)
            times.append(t)
            dims.append(i)
            state[i] += beta
    return np.asarray(times), np.asarray(dims, dtype=np.int16)
