import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy import integrate

from saf.data.event_log import SCHEMA
from saf.data.queue_state import QR_STREAMS
from saf.models import hawkes as hk

NS = 1_000_000_000


def small_model(d=2, decays=(5.0, 0.5), nb=2, bin_s=10.0, seed=1):
    rng = np.random.default_rng(seed)
    mu = rng.uniform(0.2, 1.0, (d, nb))
    alpha = rng.uniform(0.0, 0.25, (d, d, len(decays)))
    return hk.HawkesModel(tuple(f"X:s{i}" for i in range(d)), np.asarray(decays), mu, alpha, bin_s)


def brute_intensity(model, times, dims, intervals, t, i):
    """lambda_i(t) by direct summation over strictly earlier events in t's interval."""
    v = np.flatnonzero((intervals[:, 0] < t) & (t <= intervals[:, 1]))
    lo = intervals[v[0], 0] if len(v) else -np.inf
    b = min(max(int(np.ceil(t / model.bin_seconds)) - 1, 0), model.n_bins - 1)
    lam = model.mu[i, b]
    for s, j in zip(times, dims):
        if lo < s < t:
            lam += sum(model.alpha[i, j, k] * be * np.exp(-be * (t - s)) for k, be in enumerate(model.decays))
    return lam


def brute_compensator(model, times, dims, intervals, i, upto=None):
    """integral of lambda_i over valid time by numerical quadrature between event times."""
    total = 0.0
    for lo, hi in intervals:
        hi = hi if upto is None else min(hi, upto)
        if hi <= lo:
            continue
        pts = np.unique(np.concatenate([[lo, hi], times[(times > lo) & (times < hi)],
                                        np.arange(0, hi + model.bin_seconds, model.bin_seconds)]))
        pts = pts[(pts >= lo) & (pts <= hi)]
        for a, b in zip(pts[:-1], pts[1:]):
            total += integrate.quad(lambda x: brute_intensity(model, times, dims, intervals, x, i), a, b,
                                    epsabs=1e-12, epsrel=1e-12)[0]
    return total


def toy_session():
    # two intervals; a tie at t=3.0 between dims 0 and 1 (must not excite each other)
    times = np.array([0.5, 1.2, 3.0, 3.0, 3.4, 7.9, 11.0, 12.5, 13.0, 16.2, 19.0])
    dims = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1])
    intervals = np.array([[0.0, 9.0], [10.5, 19.0]])
    return hk.Session("toy", times, dims, intervals, ("X:s0", "X:s1"), 0)


# ----------------------------------------------------------------- core
def test_source_states_match_direct_sum_with_ties_and_long_gaps():
    rng = np.random.default_rng(0)
    src = np.sort(np.concatenate([rng.uniform(0, 5000, 300), [100.0, 100.0]]))
    q = np.concatenate([rng.uniform(0, 5000, 200), [100.0]])
    for beta in (3000.0, 2.0, 0.01):
        idx, r = hk._source_states(src, q, beta)
        for n in range(len(q)):
            before = src[src < q[n]]
            assert idx[n] == len(before)
            assert r[n] == pytest.approx(beta * np.exp(-beta * (q[n] - before)).sum(), rel=1e-9, abs=1e-300)


def test_loglik_matches_independent_computation():
    s = toy_session()
    m = small_model()
    ll = hk.score({"h": m}, s)["loglik"]["h"].to_numpy()
    for i in range(2):
        ev = sum(np.log(brute_intensity(m, s.times, s.dims, s.intervals, t, i)) for t in s.times[s.dims == i])
        assert ll[i] == pytest.approx(ev - brute_compensator(m, s.times, s.dims, s.intervals, i), rel=1e-8)


def test_residuals_are_compensator_increments():
    s = toy_session()
    m = small_model()
    res = hk.score({"h": m}, s, residuals=True)["residuals"]["h"]
    for i, name in enumerate(s.dim_names):
        ts = s.times[s.dims == i]
        cum = [brute_compensator(m, s.times, s.dims, s.intervals, i, upto=t) for t in ts]
        assert np.allclose(res[name], np.diff(cum, prepend=0.0), rtol=1e-7, atol=1e-10)


def test_poisson_special_case_and_bin_exposure():
    s = toy_session()
    assert hk.bin_exposure(s.intervals, 10.0, 2).tolist() == [9.0, 8.5]
    counts = np.array([[2, 3], [2, 2]])
    p = hk.poisson_tod(counts, np.array([9.0, 8.5]), s.dim_names, 10.0)
    ll = hk.score({"p": p}, s)["loglik"]["p"].to_numpy()
    mu = counts / np.array([9.0, 8.5])
    # dim 0 events in bins 0,0,0 | 1,1,1,1 ... compute directly
    b = np.clip(np.ceil(s.times / 10.0).astype(int) - 1, 0, 1)
    for i in range(2):
        exp = np.log(mu[i, b[s.dims == i]]).sum() - mu[i] @ np.array([9.0, 8.5])
        assert ll[i] == pytest.approx(exp)


def test_intersect_intervals():
    a = np.array([[0, 5], [6, 10]])
    b = np.array([[1, 7], [9, 12]])
    assert hk.intersect_intervals([a, b]).tolist() == [[1, 5], [6, 7], [9, 10]]


def test_session_rejects_events_outside_intervals():
    with pytest.raises(ValueError):
        hk.Session("x", np.array([1.0, 6.0]), np.array([0, 0]), np.array([[0.0, 5.0]]), ("a",), 0)


# -------------------------------------------------------------- fitting
def simulated_sessions(model, n_sessions, length, seed):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_sessions):
        t, d = hk.simulate(model, length, rng)
        out.append(hk.Session(f"sim{k}", t, d, np.array([[0.0, length]]), model.dim_names, 0))
    return out


def test_fit_recovers_simulated_parameters():
    true = hk.HawkesModel(("X:a", "X:b"), np.array([20.0, 1.0]),
                          np.array([[0.4, 0.8], [0.6, 0.3]]),
                          np.array([[[0.30, 0.10], [0.05, 0.00]], [[0.00, 0.20], [0.25, 0.05]]]), 2000.0)
    assert true.spectral_radius() < 1
    sessions = simulated_sessions(true, 4, 4000.0, seed=3)
    train = hk.collect(sessions, decays=[20.0, 1.0], bin_seconds=2000.0, n_bins=2, max_events_per_dim=None)
    fitted, report = hk.fit(train)
    assert report.converged.all()
    assert np.abs(fitted.alpha - true.alpha).max() < 0.05
    assert np.abs(fitted.mu - true.mu).max() / true.mu.max() < 0.15
    assert abs(fitted.spectral_radius() - true.spectral_radius()) < 0.05
    # a fitted Hawkes model beats the Poisson time-of-day model out of sample
    test = simulated_sessions(true, 1, 4000.0, seed=99)
    pois = hk.poisson_tod(train.counts, train.exposure, train.dim_names, 2000.0)
    ev = hk.evaluate({"hawkes": fitted, "poisson": pois}, test, residual_sample=10_000)
    assert (ev["loglik_per_s"]["hawkes"] > ev["loglik_per_s"]["poisson"]).all()
    tab = hk.residual_table(ev["residuals"])
    assert tab.loc["hawkes", "mean"].sub(1).abs().max() < 0.05
    assert (tab.loc["hawkes", "ks"] < tab.loc["poisson", "ks"]).all()


def test_poisson_data_gives_near_zero_excitation():
    true = hk.HawkesModel(("X:a",), np.array([5.0]), np.array([[1.0, 2.0]]), np.zeros((1, 1, 1)), 1000.0)
    train = hk.collect(simulated_sessions(true, 2, 2000.0, seed=5), decays=[5.0], bin_seconds=1000.0, n_bins=2,
                       max_events_per_dim=None)
    fitted, report = hk.fit(train)
    assert report.converged.all() and fitted.alpha.max() < 0.02
    assert np.allclose(fitted.mu, train.counts / train.exposure, rtol=0.05)


def test_subsampled_fit_is_close_to_full_fit():
    true = small_model(decays=(10.0, 1.0), nb=1, bin_s=3000.0, seed=4)
    sessions = simulated_sessions(true, 3, 3000.0, seed=7)
    full = hk.collect(sessions, decays=[10.0, 1.0], bin_seconds=3000.0, n_bins=1, max_events_per_dim=None)
    sub = hk.collect(sessions, decays=[10.0, 1.0], bin_seconds=3000.0, n_bins=1, max_events_per_dim=6000)
    assert len(sub.dims) < len(full.dims)
    assert np.allclose(np.bincount(sub.dims, weights=sub.weights), np.bincount(full.dims), rtol=1e-9)
    a_full, _ = hk.fit(full)
    a_sub, _ = hk.fit(sub)
    assert np.abs(a_full.alpha - a_sub.alpha).max() < 0.05


def test_fit_uses_a_subset_of_the_decay_grid_and_round_trips(tmp_path):
    true = small_model(decays=(10.0,), nb=1, bin_s=2000.0, seed=2)
    train = hk.collect(simulated_sessions(true, 1, 2000.0, seed=1), decays=[30.0, 10.0, 1.0], bin_seconds=2000.0,
                       n_bins=1, max_events_per_dim=None)
    m, _ = hk.fit(train, decays=[10.0])
    assert m.alpha.shape == (2, 2, 1)
    m.save(tmp_path / "m.json")
    back = hk.HawkesModel.load(tmp_path / "m.json")
    assert np.array_equal(back.alpha, m.alpha) and back.dim_names == m.dim_names
    with pytest.raises(ValueError):
        hk.fit(train, decays=[2.0])
    se = hk.standard_errors(m, train)
    assert se.shape == m.alpha.shape


# --------------------------------------------------- multi-instrument io
def write_day(d, window, intervals, rows):
    """rows: (ts_ns, group, qr_stream code, size)."""
    d.mkdir()
    n = len(rows)
    cols = {f.name: [0] * n for f in SCHEMA}
    cols["ts_recv"] = [r[0] for r in rows]
    cols["group"] = [r[1] for r in rows]
    cols["qr_stream"] = [r[2] for r in rows]
    cols["size"] = [r[3] for r in rows]
    cols["is_replace"] = [False] * n
    pq.write_table(pa.table(cols, schema=SCHEMA), d / "events.parquet")
    (d / "events_meta.json").write_text(json.dumps(dict(window_ns=window, valid_intervals_ns=intervals)))


def test_load_session_merges_instruments_and_intersects_intervals(tmp_path):
    w = [0, 100 * NS]
    write_day(tmp_path / "A", w, [[0, 60 * NS]],
              [(5 * NS, 0, 0, 10), (5 * NS, 0, 0, 5), (20 * NS, 1, 4, 1), (70 * NS, 2, 0, 1)])
    write_day(tmp_path / "B", w, [[10 * NS, 100 * NS]],
              [(20 * NS, 0, 0, 3), (30 * NS, 1, 2, 2), (40 * NS, 2, -1, 9)])
    s = hk.load_session({"A": tmp_path / "A", "B": tmp_path / "B"}, "best",
                        streams=["bid_join", "bid_cancel", "bid_execution"], name="d")
    assert s.dim_names == ("A:bid_join", "A:bid_cancel", "A:bid_execution",
                           "B:bid_join", "B:bid_cancel", "B:bid_execution")
    assert s.intervals.tolist() == [[10.0, 60.0]]
    # A's tie at 5 s is merged then dropped (outside the joint interval); A's event at 70 s too
    assert s.times.tolist() == [20.0, 20.0, 30.0]
    assert s.dims.tolist() == [1, 3, 5]                 # instrument order within the tie
    assert s.sizes.tolist() == [1, 3, 2]
    with pytest.raises(ValueError):
        hk.load_session({"A": tmp_path / "A"}, "best", streams=["bid_add"])
    assert QR_STREAMS[0] == "bid_join"
