import databento as db
import numpy as np
import pytest

from saf.data.queue_state import QR_STREAMS, SIZE_EDGES, QueueStateAccumulator, size_bucket, state_key
from saf.data.replay import replay_records
from saf.models.queue_reactive import (
    QRData, coarsen, evaluate, fit_rates, quantile_groups,
)

SECOND = 1_000_000_000
TICK = 10_000_000
J = {name: i for i, name in enumerate(QR_STREAMS)}


def rec(action, side, oid, size, cents, t, *, last=True):
    """Synthetic record; price in cents, time in seconds."""
    ts = int(t * SECOND)
    return db.MBOMsg(
        publisher_id=2, instrument_id=1, channel_id=0, ts_event=ts, ts_recv=ts, ts_in_delta=0,
        order_id=oid, action=db.Action(action), side=db.Side(side), price=cents * TICK,
        size=size, flags=128 if last else 0, sequence=int(t * 100),
    )


def accumulate(records, start=10, end=20, bin_s=5):
    acc = QueueStateAccumulator(start * SECOND, end * SECOND, bin_seconds=bin_s)
    for _ in acc.tap(replay_records(records)):
        pass
    acc.finish()
    return acc


def test_size_buckets_and_state_key():
    assert size_bucket(1) == 0 and size_bucket(99) == 0 and size_bucket(100) == 1
    assert size_bucket(150) == 2 and size_bucket(200) == 4
    assert size_bucket(10**9) == len(SIZE_EDGES) - 1
    q = dict(bid_price=10000 * TICK, bid_size=150, ask_price=10003 * TICK, ask_size=150)
    assert state_key(q) == (2, 2, 2)
    assert state_key({**q, "ask_price": 10001 * TICK}) == (0, 2, 2)
    assert state_key({**q, "ask_size": 0}) is None
    assert state_key(None) is None


def test_exposure_by_state_and_bin_and_counts_at_best():
    records = [
        rec("A", "B", 1, 150, 10000, 1),
        rec("A", "A", 2, 150, 10003, 2),            # state (2, 2, 2) from t=2
        rec("A", "B", 3, 50, 10000, 12),            # bid join -> bid 200 shares, state (2, 4, 2)
        rec("A", "B", 4, 10, 9990, 13),             # deep add: not counted, state unchanged
        rec("A", "B", 6, 20, 10001, 16),            # bid improve -> bid 20 @ 100.01, spread 2: (1, 0, 2)
        rec("T", "B", 0, 30, 10003, 18, last=False),
        rec("F", "A", 2, 30, 10003, 18, last=False),
        rec("C", "A", 2, 30, 10003, 18),            # ask execution -> ask 120: (1, 0, 1)
        rec("C", "B", 6, 20, 10001, 19),            # bid cancel at best -> back to (2, 4, 1)
    ]
    acc = accumulate(records)
    e = acc.exposure_ns / SECOND

    assert e.sum() == pytest.approx(10.0)                     # window [10, 20), always valid
    assert e[0, 2, 2, 2] == pytest.approx(2.0)                 # 10-12
    assert e[0, 2, 4, 2] == pytest.approx(3.0)                 # 12-15, split at the bin boundary
    assert e[1, 2, 4, 2] == pytest.approx(1.0)                 # 15-16
    assert e[1, 1, 0, 2] == pytest.approx(2.0)                 # 16-18
    assert e[1, 1, 0, 1] == pytest.approx(1.0)                 # 18-19
    assert e[1, 2, 4, 1] == pytest.approx(1.0)                 # 19-20, closed by finish()

    c = acc.counts
    assert c.sum() == 4                                         # the deep add is excluded
    assert c[0, 2, 2, 2, J["bid_join"]] == 1                    # credited to the pre-event state
    assert c[1, 2, 4, 2, J["bid_improve"]] == 1
    assert c[1, 1, 0, 2, J["ask_execution"]] == 1
    assert c[1, 1, 0, 1, J["bid_cancel"]] == 1
    assert acc.size_sum[J["bid_join"]] == 50 and acc.size_sum[J["ask_execution"]] == 30


def test_invalid_quote_has_no_exposure_and_arrivals_need_a_valid_pre_quote():
    records = [
        rec("A", "B", 1, 150, 10000, 1),
        rec("A", "B", 3, 50, 10000, 12),            # one-sided book: no state, not counted
        rec("A", "A", 2, 150, 10003, 14),           # quote becomes valid at t=14
        rec("C", "B", 3, 50, 10000, 17),            # counted: bid cancel at best
    ]
    acc = accumulate(records)
    assert acc.exposure_ns.sum() / SECOND == pytest.approx(6.0)   # 14-20
    assert acc.counts.sum() == 1
    assert acc.counts[..., J["bid_cancel"]].sum() == 1


def test_steps_pass_through_unchanged():
    records = [rec("A", "B", 1, 150, 10000, 1), rec("A", "A", 2, 150, 10003, 2)]
    acc = QueueStateAccumulator(10 * SECOND, 20 * SECOND)
    direct = list(replay_records(records))
    tapped = list(acc.tap(replay_records(records)))
    assert [s.quote_after for s in tapped] == [s.quote_after for s in direct]


# ------------------------------------------------------------------ model
def synthetic(rates_by_bid, exposure_by_bid, n_bins=2, k=4, seed=0):
    """One spread group, bid-dependent rates for stream 0 only."""
    rng = np.random.default_rng(seed)
    exp = np.zeros((n_bins, 3, k, k))
    cnt = np.zeros((n_bins, 3, k, k, len(QR_STREAMS)), dtype=np.int64)
    for b, (lam, e) in enumerate(zip(rates_by_bid, exposure_by_bid)):
        exp[:, 0, b, 0] = e / n_bins
        cnt[:, 0, b, 0, 0] = rng.poisson(lam * e / n_bins, size=n_bins)
    return QRData(exp, cnt, np.ones(len(QR_STREAMS)), np.ones(len(QR_STREAMS)))


def test_fit_rates_recovers_state_rates_and_backs_off_thin_states():
    data = synthetic([1.0, 5.0, 20.0, 3.0], [1e5, 1e5, 1e5, 10.0])
    rates, exp, thin = fit_rates(data, min_exposure_s=60)
    assert rates[0, 0, 0, 0] == pytest.approx(1.0, rel=0.02)
    assert rates[0, 1, 0, 0] == pytest.approx(5.0, rel=0.02)
    assert rates[0, 2, 0, 0] == pytest.approx(20.0, rel=0.02)
    assert thin[0, 3, 0] and not thin[0, 0, 0]
    pooled = data.counts[..., 0].sum() / data.exposure_s.sum()
    assert rates[0, 3, 0, 0] == pytest.approx(pooled)            # thin state uses the pooled rate
    assert rates[1, 0, 0, 0] == 0.0                              # no exposure anywhere: no NaN


def test_coarsen_preserves_totals_and_quantile_groups_are_increasing():
    data = synthetic([1.0, 5.0, 20.0, 3.0], [1e5, 2e5, 1e5, 1e5])
    starts = quantile_groups(data, "bid", 2)
    assert starts[0] == 0 and starts == sorted(set(starts))
    coarse = coarsen(data, starts, [0])
    assert coarse.exposure_s.sum() == pytest.approx(data.exposure_s.sum())
    assert coarse.counts.sum() == data.counts.sum()
    assert coarse.exposure_s.shape[2] == len(starts)


def test_evaluate_prefers_queue_reactive_when_rates_depend_on_state():
    lam, e = [1.0, 5.0, 20.0, 3.0], [1e4, 1e4, 1e4, 1e4]
    train, valid = synthetic(lam, e, seed=1), synthetic(lam, e, seed=2)
    res = evaluate(train, valid)
    assert res.loc["bid_join", "gain_qr"] > 0
    assert res.loc["bid_join", "gain_tod"] == pytest.approx(0, abs=0.05)
