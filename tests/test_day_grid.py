import databento as db
import numpy as np

from saf.data.day_grid import GridTap
from saf.data.queue_state import QueueStateAccumulator
from saf.data.replay import replay_records

SECOND = 1_000_000_000
TICK = 10_000_000


def rec(action, side, oid, size, cents, t, *, last=True):
    ts = int(t * SECOND)
    return db.MBOMsg(
        publisher_id=2, instrument_id=1, channel_id=0, ts_event=ts, ts_recv=ts, ts_in_delta=0,
        order_id=oid, action=db.Action(action), side=db.Side(side), price=cents * TICK,
        size=size, flags=128 if last else 0, sequence=int(t * 100),
    )


SCENARIO = [
    rec("A", "B", 1, 150, 10000, 1),
    rec("A", "A", 2, 150, 10003, 2),            # valid from t=2: bid 100.00 x ask 100.03
    rec("A", "B", 3, 50, 10000, 12.5),          # join
    rec("A", "B", 4, 10, 9990, 13.5),           # 10 ticks behind
    rec("A", "B", 6, 20, 10001, 16.5),          # improve -> mid up
    rec("T", "B", 0, 150, 10003, 18.5, last=False),
    rec("F", "A", 2, 150, 10003, 18.5, last=False),
    rec("C", "A", 2, 150, 10003, 18.5),         # ask side empties -> invalid from 18.5
]


def run(records, start=10, end=20):
    g = GridTap(start * SECOND, end * SECOND)
    acc = QueueStateAccumulator(start * SECOND, end * SECOND, bin_seconds=5)
    for _ in g.tap(acc.tap(replay_records(records))):
        pass
    g.finish()
    acc.finish()
    return g, acc


def test_grid_quotes_and_labels():
    g, _ = run(SCENARIO)
    a = g.arrays()["grid"]
    assert g.n == 10 and a["valid"][:9].all() and not a["valid"][9]          # t=19 sees the invalid quote
    assert a["quote"][0].tolist() == [10000 * TICK, 150, 10003 * TICK, 150]
    assert a["quote"][3].tolist() == [10000 * TICK, 200, 10003 * TICK, 150]  # after the 12.5 s join
    # t=10..16: next change is the improvement at 16.5 (up); t=17,18: quote turns invalid next -> censored
    assert a["y_up"].tolist() == [1] * 7 + [-1] * 3
    assert np.allclose(a["delay_s"][:7], 6.5 - np.arange(7))
    assert a["censored"].tolist() == [False] * 7 + [True] * 3


def test_placement_and_top_counts():
    g, acc = run(SCENARIO)
    out = g.arrays()
    pl = out["placement"]
    assert pl["dist"].tolist() == [0, 10, -1] and pl["side"].tolist() == [0, 0, 0]
    assert pl["sec"].tolist() == [2, 3, 6] and pl["replace"].tolist() == [0, 0, 0]
    top = out["top_counts"]
    assert top[2, 0] == 1 and top[3, 0] == 0 and top[6, 0] == 1           # deep add not at the best
    assert top[8, 3] == 1                                                    # ask execution at the best
    assert top.sum() == acc.event_count.sum()                                # same population as queue-reactive
    assert g.offgrid_adds == 0 and g.mid_changes == 3      # first valid quote, improvement, then invalid


def test_empty_day_is_all_censored():
    g, _ = run(SCENARIO[:1])
    a = g.arrays()
    assert not a["grid"]["valid"].any() and (a["grid"]["y_up"] == -1).all()
    assert len(a["placement"]["dist"]) == 0
