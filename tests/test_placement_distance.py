from datetime import UTC, datetime, timedelta

import databento as db
import pytest

from scripts.placement_distance import collect_distances
from saf.data.binning import _to_ns
from saf.data.replay import replay_records


START = datetime(2026, 10, 27, 13, 45, tzinfo=UTC)
END = START + timedelta(seconds=5)
CENT = 10_000_000


def record(action, side, order_id, price, offset, *, sequence=None, flags=128, size=10):
    timestamp = _to_ns(START) + int(offset * 1_000_000_000)
    return db.MBOMsg(
        publisher_id=2, instrument_id=15144, channel_id=0,
        ts_event=timestamp, ts_recv=timestamp, ts_in_delta=0,
        action=db.Action(action), side=db.Side(side), order_id=order_id,
        price=price * CENT, size=size, flags=flags,
        sequence=sequence if sequence is not None else int(offset + 10),
    )


def initial():
    return [record("A", "B", 1, 10000, -2), record("A", "A", 2, 10004, -1)]


def end_record(offset=5):
    return record("N", "N", 0, 0, offset)


def collect(records, **kwargs):
    return collect_distances(replay_records(records, capture_event_quotes=True),
                             start=START, end=END, **kwargs)


def test_improving_order_uses_quote_before_it_changes_the_best():
    groups, skipped = collect(initial() + [record("A", "B", 3, 10001, 1), end_record()])

    assert groups["bid_add"] == {-CENT: 1}
    assert not skipped


def test_cancel_before_add_in_same_flast_group_updates_reference():
    records = initial() + [
        record("A", "B", 4, 9999, -.5),
        record("C", "B", 1, 10000, 1, sequence=20, flags=0),
        record("A", "B", 3, 9998, 1, sequence=21), end_record(),
    ]
    plain = list(replay_records(records))
    captured = list(replay_records(records, capture_event_quotes=True))
    for before, after in zip(plain, captured, strict=True):
        assert before.quote_before == after.quote_before
        assert before.quote_after == after.quote_after
        assert before.events == after.events
    assert captured[-2].quote_before["bid_price"] == 10000 * CENT
    assert captured[-2].event_quotes_before[1]["bid_price"] == 9999 * CENT
    groups, _ = collect_distances(captured, start=START, end=END)

    assert groups["bid_add"] == {CENT: 1}


def test_replacement_uses_reference_before_entire_cancel_add_message():
    records = initial() + [
        record("A", "B", 4, 9999, -.5),
        record("C", "B", 1, 10000, 1, sequence=20, flags=0),
        record("A", "B", 3, 9998, 1, sequence=20), end_record(),
    ]
    groups, _ = collect(records)

    assert groups["bid_replacement"] == {2 * CENT: 1}
    assert not groups["bid_add"]


def test_ask_distances_have_positive_sign_away_from_best():
    groups, _ = collect(initial() + [record("A", "A", 3, 10007, 1), end_record()])

    assert groups["ask_add"] == {3 * CENT: 1}


def test_snapshot_additions_are_not_placement_samples():
    records = initial() + [
        record("R", "N", 0, 0, 1, sequence=0, flags=32),
        record("A", "B", 3, 10000, 1, sequence=1, flags=32),
        record("A", "A", 4, 10004, 1, sequence=2, flags=160), end_record(),
    ]
    groups, skipped = collect(records)

    assert not any(groups.values())
    assert not skipped


def test_missing_pre_message_quote_is_reported_not_imputed():
    records = [record("R", "N", 0, 0, -1),
               record("A", "B", 1, 10000, 1),
               record("A", "A", 2, 10004, 2), end_record()]
    groups, skipped = collect(records)

    assert not any(groups.values())
    assert skipped == {"bid_add": 1, "ask_add": 1}


def test_incomplete_window_is_rejected():
    with pytest.raises(ValueError, match="complete analysis window"):
        collect(initial() + [end_record(3)])


def test_share_weighting_sums_sizes_instead_of_counting_adds():
    records = initial() + [
        record("A", "B", 3, 9998, 1, size=100),
        record("A", "B", 4, 9998, 2, size=25),
        record("A", "B", 5, 9997, 3, size=5), end_record(),
    ]
    events, _ = collect(records)
    shares, skipped = collect(records, weighting="shares")

    assert events["bid_add"] == {2 * CENT: 2, 3 * CENT: 1}
    assert shares["bid_add"] == {2 * CENT: 125, 3 * CENT: 5}
    assert not skipped


def test_replacement_share_flow_counts_full_new_size_once():
    records = initial() + [
        record("C", "B", 1, 10000, 1, sequence=20, flags=0),
        record("A", "B", 3, 9998, 1, sequence=20, size=75), end_record(),
    ]
    groups, _ = collect(records, weighting="shares")

    assert groups["bid_replacement"] == {2 * CENT: 75}
    assert not groups["bid_add"]


def test_skipped_share_totals_use_add_size():
    records = [record("R", "N", 0, 0, -1),
               record("A", "B", 1, 10000, 1, size=100),
               record("A", "A", 2, 10004, 2, size=25), end_record()]
    groups, skipped = collect(records, weighting="shares")

    assert not any(groups.values())
    assert skipped == {"bid_add": 100, "ask_add": 25}
