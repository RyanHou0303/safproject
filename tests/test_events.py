import databento as db
import pytest

from saf.data.events import classify_event


def make_record(
    action: str,
    side: str,
    order_id: int = 1001,
    size: int = 30,
    *,
    last: bool = True,
    sequence: int = 1,
    publisher_id: int = 2,
    instrument_id: int = 12345,
    channel_id: int = 0,
    snapshot: bool = False,
) -> db.MBOMsg:
    """Create a synthetic record with explicit source and message boundaries."""
    return db.MBOMsg(
        publisher_id=publisher_id,
        instrument_id=instrument_id,
        ts_event=0,
        ts_recv=0,
        order_id=order_id,
        action=db.Action(action),
        side=db.Side(side),
        price=100 * 1_000_000_000,
        size=size,
        flags=(128 if last else 0) | (32 if snapshot else 0),
        channel_id=channel_id,
        sequence=sequence,
        ts_in_delta=0,
    )


@pytest.mark.parametrize(
    "action, side, expected_stream",
    [
        ("A", "B", "bid_add"),
        ("A", "A", "ask_add"),
        ("C", "B", "bid_cancel"),
        ("C", "A", "ask_cancel"),
    ],
)
def test_add_and_cancel(action, side, expected_stream):
    record = make_record(action, side)

    events = classify_event([record])

    assert len(events) == 1
    assert events[0].stream == expected_stream
    assert events[0].record is record
    assert not events[0].is_replace


@pytest.mark.parametrize(
    "resting_side, expected_stream",
    [("B", "bid_execution"), ("A", "ask_execution")],
)
@pytest.mark.parametrize("include_trade", [True, False])
def test_execution_is_counted_once(
    resting_side, expected_stream, include_trade
):
    fill = make_record("F", resting_side, last=False)
    cancel = make_record("C", resting_side)
    records = [fill, cancel]

    if include_trade:
        aggressor_side = "A" if resting_side == "B" else "B"
        trade = make_record("T", aggressor_side, order_id=0, last=False)
        records.insert(0, trade)

    events = classify_event(records)

    assert len(events) == 1
    assert events[0].stream == expected_stream
    assert events[0].record is fill
    assert events[0].linked_record is cancel
    assert events[0].record.size == 30
    assert not events[0].is_replace


def test_replacement_keeps_both_legs_marked():
    old_order = make_record("C", "B", order_id=1001, last=False)
    new_order = make_record("A", "B", order_id=2001, size=40)

    events = classify_event([old_order, new_order])

    assert [event.stream for event in events] == ["bid_cancel", "bid_add"]
    assert all(event.is_replace for event in events)
    assert events[0].record is old_order
    assert events[1].record is new_order
    assert events[0].linked_record is new_order
    assert events[1].linked_record is old_order


def test_incomplete_event_is_rejected():
    record = make_record("A", "B", last=False)

    with pytest.raises(ValueError, match="missing F_LAST"):
        classify_event([record])


@pytest.mark.parametrize(
    "order_id, side, size",
    [(1002, "B", 30), (1001, "A", 30), (1001, "B", 20)],
)
def test_mismatched_fill_and_cancel_are_rejected(order_id, side, size):
    fill = make_record("F", "B", last=False)
    cancel = make_record("C", side, order_id=order_id, size=size)

    with pytest.raises(ValueError, match="do not match"):
        classify_event([fill, cancel])


def test_two_cancellations_in_one_complete_group():
    first = make_record("C", "B", order_id=3832, size=14,
                        sequence=1115903275, last=False)
    second = make_record("C", "B", order_id=3872, size=1,
                         sequence=1115903276)

    events = classify_event([first, second])

    assert [event.stream for event in events] == ["bid_cancel", "bid_cancel"]
    assert [event.record for event in events] == [first, second]
    assert all(not event.is_replace for event in events)


def test_cancel_and_add_from_different_messages_are_not_a_replacement():
    cancel = make_record("C", "B", sequence=10, last=False)
    add = make_record("A", "B", order_id=2001, sequence=11)

    events = classify_event([cancel, add])

    assert [event.stream for event in events] == ["bid_cancel", "bid_add"]
    assert all(not event.is_replace for event in events)
    assert all(event.linked_record is None for event in events)


def test_execution_between_independent_messages_is_counted_once():
    cancel = make_record("C", "A", sequence=10, last=False)
    trade = make_record("T", "A", order_id=0, sequence=11, last=False)
    fill = make_record("F", "B", sequence=11, last=False)
    reduction = make_record("C", "B", sequence=11, last=False)
    add = make_record("A", "B", sequence=12)

    events = classify_event([cancel, trade, fill, reduction, add])

    assert [event.stream for event in events] == [
        "ask_cancel", "bid_execution", "bid_add",
    ]
    assert [event.record for event in events] == [cancel, fill, add]
    assert events[1].linked_record is reduction
    assert all(not event.is_replace for event in events)


def test_replacement_inside_multi_message_group_keeps_linked_legs():
    old = make_record("C", "B", sequence=10, last=False)
    new = make_record("A", "B", order_id=2001, sequence=10, last=False)
    unrelated = make_record("C", "A", sequence=11)

    events = classify_event([old, new, unrelated])

    assert [event.stream for event in events] == [
        "bid_cancel", "bid_add", "ask_cancel",
    ]
    assert [event.is_replace for event in events] == [True, True, False]
    assert events[0].linked_record is new
    assert events[1].linked_record is old


def test_sequence_runs_preserve_input_order_without_global_regrouping():
    records = [
        make_record("C", "B", sequence=11, last=False),
        make_record("A", "A", sequence=10, last=False),
        make_record("A", "B", sequence=11),
    ]

    events = classify_event(records)

    assert [event.record for event in events] == records
    assert all(not event.is_replace for event in events)


def test_fill_cannot_be_paired_across_sequence_boundary():
    fill = make_record("F", "B", sequence=10, last=False)
    cancel = make_record("C", "B", sequence=11)

    with pytest.raises(ValueError, match="Unsupported.*F"):
        classify_event([fill, cancel])


@pytest.mark.parametrize(
    "other_source", [{"publisher_id": 3}, {"instrument_id": 54321},
                     {"channel_id": 1}],
)
def test_mixed_sources_are_rejected(other_source):
    first = make_record("C", "B", last=False)
    second = make_record("C", "B", sequence=2, **other_source)

    with pytest.raises(ValueError, match="one.*source"):
        classify_event([first, second])


def test_multi_sequence_snapshot_does_not_produce_arrivals():
    records = [
        make_record("A", "B", sequence=10, last=False, snapshot=True),
        make_record("A", "A", sequence=11, snapshot=True),
    ]

    assert classify_event(records) == []


def test_mixed_snapshot_and_incremental_group_is_still_rejected():
    records = [
        make_record("A", "B", last=False, snapshot=True),
        make_record("A", "A", sequence=2),
    ]

    with pytest.raises(ValueError, match="Mixed snapshot"):
        classify_event(records)


def test_multiple_complete_groups_are_still_rejected():
    records = [make_record("C", "B"), make_record("C", "A", sequence=2)]

    with pytest.raises(ValueError, match="one complete event"):
        classify_event(records)
