import databento as db
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from saf.data.event_log import SCHEMA, STREAMS, EventLogger
from saf.data.queue_state import QR_STREAMS, QueueStateAccumulator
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
    rec("A", "A", 2, 150, 10003, 2),            # valid from t=2, spread 3 ticks
    rec("A", "B", 3, 50, 10000, 12),            # join
    rec("A", "B", 4, 10, 9990, 13),             # deep add, 10 ticks behind
    rec("A", "B", 6, 20, 10001, 16),            # improve, 1 tick inside
    rec("T", "B", 0, 30, 10003, 18, last=False),
    rec("F", "A", 2, 30, 10003, 18, last=False),
    rec("C", "A", 2, 30, 10003, 18),            # ask execution at the best
    rec("C", "B", 6, 20, 10001, 19),            # bid cancel at the best
]


def run(records, tmp_path, chunk_rows=2_000_000, start=10, end=20):
    log = EventLogger(tmp_path / "events.parquet", start * SECOND, end * SECOND, chunk_rows=chunk_rows)
    acc = QueueStateAccumulator(start * SECOND, end * SECOND, bin_seconds=5)
    for _ in log.tap(acc.tap(replay_records(records))):
        pass
    log.finish()
    acc.finish()
    return log, acc, pq.read_table(tmp_path / "events.parquet").to_pydict()


def test_rows_columns_and_codes(tmp_path):
    log, _, t = run(SCENARIO, tmp_path)
    assert log.rows == 5
    assert t["ts_recv"] == [s * SECOND for s in (12, 13, 16, 18, 19)]
    assert t["group"] == [0, 1, 2, 3, 4]
    assert [STREAMS[s] for s in t["stream"]] == ["bid_add", "bid_add", "bid_add", "ask_execution", "bid_cancel"]
    assert [QR_STREAMS[q] if q >= 0 else None for q in t["qr_stream"]] == \
        ["bid_join", None, "bid_improve", "ask_execution", "bid_cancel"]
    assert t["dist_ticks"] == [0, 10, -1, 0, 0]
    assert t["size"] == [50, 10, 20, 30, 20]
    assert t["spread_ticks"] == [3, 3, 3, 2, 2]
    assert t["bid_size"] == [150, 200, 200, 20, 20]
    assert t["ask_size"] == [150, 150, 150, 150, 120]
    assert t["is_replace"] == [False] * 5
    assert log.valid_intervals == [(10 * SECOND, 20 * SECOND)]


def test_chunked_writes_match_single_write(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, _, one = run(SCENARIO, tmp_path / "a")
    log, _, many = run(SCENARIO, tmp_path / "b", chunk_rows=2)
    assert one == many
    assert pq.ParquetFile(tmp_path / "b" / "events.parquet").num_row_groups > 1


def test_counts_agree_with_queue_reactive_accumulator(tmp_path):
    log, acc, _ = run(SCENARIO, tmp_path)
    assert log.qr_counts == acc.event_count.tolist()
    assert sum(log.stream_counts) == log.rows
    assert sum(r - l for l, r in log.valid_intervals) == acc.exposure_ns.sum()


def test_gap_in_valid_quote_splits_intervals_and_skips_events(tmp_path):
    records = [
        rec("A", "B", 1, 150, 10000, 1),
        rec("A", "A", 2, 150, 10003, 2),
        rec("C", "A", 2, 150, 10003, 13),           # ask side empties: invalid from t=13
        rec("A", "B", 3, 50, 10000, 14),            # not logged (no valid pre-group quote)
        rec("A", "A", 5, 100, 10003, 16),           # valid again from t=16
        rec("C", "B", 3, 50, 10000, 18),
    ]
    log, acc, t = run(records, tmp_path)
    assert log.valid_intervals == [(10 * SECOND, 13 * SECOND), (16 * SECOND, 20 * SECOND)]
    assert t["ts_recv"] == [13 * SECOND, 18 * SECOND]      # the cancel that emptied the ask, and the later cancel
    assert sum(r - l for l, r in log.valid_intervals) == acc.exposure_ns.sum()


def test_empty_window_writes_typed_empty_file(tmp_path):
    log, _, t = run(SCENARIO[:2], tmp_path)
    assert log.rows == 0 and t["ts_recv"] == []
    assert log.meta()["valid_seconds"] == pytest.approx(10.0)


# ------------------------------------------------------------ tie policy
import json

import numpy as np

from saf.data.event_log import collapse_ties, load_hawkes_events


def test_collapse_merges_same_stream_within_a_group_only():
    cols = {
        "ts_recv": np.array([5, 5, 5, 7, 7, 9]),
        "group": np.array([0, 0, 0, 1, 1, 2]),
        "stream": np.array([2, 2, 4, 2, 2, 2], dtype=np.int8),   # sweep: two fills in group 0
        "size": np.array([10, 20, 5, 1, 2, 3]),
    }
    out = collapse_ties(cols, "stream")
    assert out["ts_recv"].tolist() == [5, 5, 7, 9]
    assert out["code"].tolist() == [2, 4, 2, 2]                   # the group-0 cancel stays separate
    assert out["size"].tolist() == [30, 5, 3, 3]
    assert out["n_merged"].tolist() == [2, 1, 2, 1]
    for c in np.unique(out["code"]):
        assert np.all(np.diff(out["ts_recv"][out["code"] == c]) > 0)   # no same-stream ties left


def test_collapse_drops_rows_outside_the_selection():
    cols = {"ts_recv": np.array([1, 2, 3]), "group": np.array([0, 1, 2]),
            "qr_stream": np.array([-1, 0, -1], dtype=np.int8), "size": np.array([1, 2, 3])}
    out = collapse_ties(cols, "qr_stream")
    assert out["ts_recv"].tolist() == [2] and out["code"].tolist() == [0]
    empty = collapse_ties({**cols, "qr_stream": np.array([-1, -1, -1], dtype=np.int8)}, "qr_stream")
    assert len(empty["ts_recv"]) == 0


def test_load_hawkes_events_reads_a_day(tmp_path):
    log, _, _ = run(SCENARIO, tmp_path)
    (tmp_path / "events_meta.json").write_text(json.dumps(log.meta()))
    best = load_hawkes_events(tmp_path, "best")
    assert best["streams"][0] == "bid_join" and len(best["ts_recv"]) == 4      # deep add dropped
    allv = load_hawkes_events(tmp_path, "all", extra_columns=("dist_ticks",))
    assert len(allv["ts_recv"]) == 5 and allv["dist_ticks"].tolist() == [0, 10, -1, 0, 0]
    assert allv["valid_intervals_ns"] == [[10 * SECOND, 20 * SECOND]]
    with pytest.raises(ValueError):
        load_hawkes_events(tmp_path, "deep")


def test_load_hawkes_events_collapses_across_row_groups(tmp_path):
    # a sweep group (two ask executions) split across row groups must still collapse to one event
    cols = {f.name: [] for f in SCHEMA}
    rows = [(1, 0, 3, 10), (2, 1, 3, 5), (2, 1, 3, 7), (2, 1, 5, 1), (4, 2, 3, 2)]
    for ts, g, s, size in rows:
        for k in cols:
            cols[k].append(0)
        cols["ts_recv"][-1], cols["group"][-1], cols["stream"][-1], cols["size"][-1] = ts, g, s, size
        cols["qr_stream"][-1] = -1
    cols["is_replace"] = [False] * len(rows)
    pq.write_table(pa.table(cols, schema=SCHEMA), tmp_path / "events.parquet", row_group_size=2)
    assert pq.ParquetFile(tmp_path / "events.parquet").num_row_groups == 3
    (tmp_path / "events_meta.json").write_text(json.dumps({"valid_intervals_ns": [[0, 10]]}))
    out = load_hawkes_events(tmp_path, "all")
    assert out["ts_recv"].tolist() == [1, 2, 2, 4]
    assert out["code"].tolist() == [3, 3, 5, 3]
    assert out["size"].tolist() == [10, 12, 1, 2] and out["n_merged"].tolist() == [1, 2, 1, 1]
