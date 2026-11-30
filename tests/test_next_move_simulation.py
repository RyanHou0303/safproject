"""Synthetic checks for the shared next-move simulator."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from saf.data.event_log import SCHEMA
from saf.data.queue_state import QR_STREAMS
from saf.models.hawkes import HawkesModel, Session
from saf.simulation import next_move as nm

EDGES = (np.array([1.0, 100.0]), np.array([1.0, 100.0]))
IDX = {s: i for i, s in enumerate(QR_STREAMS)}


def sampler(join=40.0, remove=1.0):
    """Every join adds `join` shares; every removal takes fraction `remove` of the queue."""
    values = np.array([join if nm.IS_JOIN[i] else remove for i in range(8) for _ in range(2)])
    offset = np.arange(16).reshape(8, 2)
    return nm.SizeSampler(EDGES, values.astype(float), offset, np.ones((8, 2), np.int64))


def start(n=1, bid=50, ask=50, spread=2, excitation=None):
    return nm.StartState(np.full(n, bid, float), np.full(n, ask, float), np.full(n, spread), np.zeros(n, int),
                         excitation)


def tod(**rates):
    r = np.zeros((1, 8))
    for k, v in rates.items():
        r[0, IDX[k]] = v
    return nm.TodRates(r)


def test_single_stream_outcomes():
    rng = np.random.default_rng(0)
    for stream, expect in [("ask_cancel", nm.UP), ("bid_execution", nm.DOWN),
                           ("bid_improve", nm.UP), ("ask_improve", nm.DOWN)]:
        sim = nm.simulate_rates(tod(**{stream: 5.0}), start(3), sampler(), 20, rng)
        col = "n_up" if expect == nm.UP else "n_down"
        assert (sim[col] == 20).all(), stream


def test_improve_impossible_at_one_tick():
    sim = nm.simulate_rates(tod(bid_improve=5.0), start(2, spread=1), sampler(), 10,
                            np.random.default_rng(1), t_cap=2.0)
    assert (sim.n_open == 10).all()


def test_partial_removals_do_not_empty_queue():
    # removing half the queue never empties it; only joins otherwise -> all paths unfinished
    sim = nm.simulate_rates(tod(bid_cancel=50.0, ask_cancel=50.0), start(2), sampler(remove=0.5), 10,
                            np.random.default_rng(2), t_cap=0.5)
    assert (sim.n_open == 10).all()


def test_competing_streams_match_rate_ratio():
    # P(up) = rate(ask empties) / total = 3 / (3 + 1)
    sim = nm.simulate_rates(tod(ask_cancel=3.0, bid_cancel=1.0), start(1), sampler(), 20_000,
                            np.random.default_rng(3))
    assert sim.n_up[0] / 20_000 == pytest.approx(0.75, abs=0.01)
    assert sim.mean_delay_s[0] == pytest.approx(1 / 4.0, rel=0.03)


def test_queue_reactive_rates_follow_queue_bucket():
    # ask cancels only happen while the ask queue is in the upper bucket (>= 100 shares)
    qr = np.zeros((3, 2, 2, 8))
    qr[:, :, 1, IDX["ask_cancel"]] = 10.0
    qr[:, :, :, IDX["ask_join"]] = 1.0
    rates = nm.QueueReactiveTodRates(qr, np.ones((1, 8)), EDGES)
    rng = np.random.default_rng(4)
    small = nm.simulate_rates(rates, start(1, ask=50), sampler(join=10.0), 2000, rng, t_cap=0.5)
    big = nm.simulate_rates(rates, start(1, ask=150), sampler(join=10.0), 2000, rng, t_cap=0.5)
    # from 50 shares, five joins (~5 s at rate 1) are needed before cancels can start
    assert small.n_up[0] < 0.02 * 2000
    assert big.n_up[0] > 0.95 * 2000


def _hawkes(alpha_scale=0.0, mu=None):
    names = tuple(f"X:{s}" for s in QR_STREAMS)
    mu = np.zeros((8, 1)) if mu is None else mu
    alpha = np.zeros((8, 8, 1))
    alpha[IDX["ask_cancel"], IDX["ask_join"], 0] = alpha_scale
    return HawkesModel(names, np.array([100.0]), mu, alpha, 900.0)


def test_hawkes_without_excitation_matches_poisson():
    mu = np.zeros((8, 1))
    mu[IDX["ask_cancel"]], mu[IDX["bid_cancel"]] = 3.0, 1.0
    model = _hawkes(0.0, mu)
    st = start(1, excitation=np.zeros((1, 8, 1)))
    sim = nm.simulate_hawkes(model, st, sampler(), 20_000, np.random.default_rng(5))
    assert sim.n_up[0] / 20_000 == pytest.approx(0.75, abs=0.01)


def test_hawkes_history_drives_forecast():
    # only excitation from recent ask joins can produce ask cancels (up moves)
    mu = np.zeros((8, 1))
    mu[IDX["bid_cancel"]] = 1.0
    model = _hawkes(5.0, mu)
    hot = np.zeros((1, 8, 1))
    hot[0, IDX["ask_join"], 0] = 100.0 * 10            # ten very recent ask joins
    rng = np.random.default_rng(6)
    p_cold = nm.simulate_hawkes(model, start(1, excitation=np.zeros((1, 8, 1))), sampler(), 2000, rng)
    p_hot = nm.simulate_hawkes(model, start(1, excitation=hot), sampler(), 2000, rng)
    assert p_cold.n_up[0] == 0
    assert p_hot.n_up[0] > 0.9 * 2000


def test_excitation_uses_strictly_past_events_within_interval():
    names = tuple(f"X:{s}" for s in QR_STREAMS)
    sess = Session("d", np.array([1.0, 2.0, 6.0]), np.array([0, 0, 0]), np.array([[0.0, 5.0], [5.5, 10.0]]),
                   names, 0)
    model = HawkesModel(names, np.array([1.0]), np.zeros((8, 1)), np.zeros((8, 8, 1)), 900.0)
    s = nm.hawkes_excitation(model, sess, np.array([2.0, 3.0, 5.2, 7.0]))
    assert s[0, 0, 0] == pytest.approx(np.exp(-1.0))                     # event at t=2 excluded
    assert s[1, 0, 0] == pytest.approx(np.exp(-2.0) + np.exp(-1.0))
    assert np.isnan(s[2]).all()                                          # between intervals
    assert s[3, 0, 0] == pytest.approx(np.exp(-1.0))                     # history reset at 5.5


def test_forecast_is_reproducible_across_workers_and_flags_failures():
    st = start(7)
    st.bid_size[3] = 0
    a = nm.forecast("rates", tod(ask_cancel=2.0, bid_cancel=1.0), st, sampler(), n_paths=50, seed=9,
                    chunk_points=2, n_jobs=1)
    b = nm.forecast("rates", tod(ask_cancel=2.0, bid_cancel=1.0), st, sampler(), n_paths=50, seed=9,
                    chunk_points=2, n_jobs=2)
    pd.testing.assert_frame_equal(a, b)
    assert a.status[3] == "failed" and np.isnan(a.p_up[3])
    ok = a.drop(index=3)
    assert ((ok.p_up > 0) & (ok.p_up < 1)).all()


def _events_file(tmp_path, rows):
    cols = {f.name: [] for f in SCHEMA}
    for r in rows:
        for k in cols:
            cols[k].append(r.get(k, False if k == "is_replace" else 0))
    path = tmp_path / "events.parquet"
    pq.write_table(pa.table({k: pa.array(v, type=SCHEMA.field(k).type) for k, v in cols.items()}, schema=SCHEMA),
                   path)
    return path


def test_size_sampler_raw_rows_and_merged_events(tmp_path):
    # one sweep: two bid executions of 30 shares in one group against a 50-share bid queue
    base = dict(stream=2, spread_ticks=1, bid_size=50, ask_size=200)
    path = _events_file(tmp_path, [dict(base, group=0, qr_stream=IDX["bid_execution"], size=30),
                                   dict(base, group=0, qr_stream=IDX["bid_execution"], size=30),
                                   dict(base, group=1, stream=1, qr_stream=IDX["ask_join"], size=40)])
    raw = nm.fit_size_sampler([path], EDGES, merged=False)
    merged = nm.fit_size_sampler([path], EDGES, merged=True)
    i = IDX["bid_execution"]
    v_raw = raw.values[raw.offset[i, 0]: raw.offset[i, 0] + raw.length[i, 0]]
    v_m = merged.values[merged.offset[i, 0]: merged.offset[i, 0] + merged.length[i, 0]]
    assert sorted(v_raw) == pytest.approx([0.6, 1.0])      # 30/50, then 30/20 capped at 1
    assert list(v_m) == pytest.approx([1.0])                # 60/50 capped at 1
    j = IDX["ask_join"]
    assert raw.values[raw.offset[j, 1]: raw.offset[j, 1] + raw.length[j, 1]].tolist() == [40.0]
