from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import databento as db
import numpy as np
import pytest

from scripts.replay_poisson_day import analyze_steps, resolve_session
from saf.data.binning import _to_ns
from saf.data.replay import replay_records


START = datetime(2026, 10, 27, 13, 45, tzinfo=UTC)
SECOND = 1_000_000_000


def record(action, offset, *, side="B", order_id=1, price=100, size=10, flags=128):
    timestamp = _to_ns(START) + int(offset * SECOND)
    return db.MBOMsg(
        publisher_id=2, instrument_id=15144, channel_id=0,
        ts_recv=timestamp, ts_event=timestamp, ts_in_delta=0,
        action=db.Action(action), side=db.Side(side), order_id=order_id,
        price=price * SECOND, size=size, flags=flags, sequence=int(offset + 10),
    )


def initialized():
    return [record("A", -2),
            record("A", -1, side="A", order_id=2, price=101)]


def finish(offset):
    return record("N", offset, side="N", order_id=0, size=0)


def test_counts_arrivals_not_shares_and_includes_zero_count_seconds():
    records = initialized() + [
        record("A", .5, order_id=3, size=50),
        record("C", 2.5, order_id=3, size=50),
        finish(5),
    ]

    result = analyze_steps(replay_records(records), start=START, end=START + timedelta(seconds=5))

    np.testing.assert_array_equal(result.second_exposure_ns, [SECOND] * 5)
    assert result.second_counts[:, 0].tolist() == [1, 0, 0, 0, 0]
    assert result.second_counts[:, 4].tolist() == [0, 0, 1, 0, 0]
    assert result.summary["constant_rates_per_second"]["bid_add"] == .2
    assert result.summary["counts"]["bid_cancel"] == 1
    assert result.second_shares[:, 0].tolist() == [50, 0, 0, 0, 0]
    assert result.second_shares[:, 4].tolist() == [0, 0, 50, 0, 0]
    assert result.summary["shares"]["bid_add"] == 50
    assert result.summary["shares_per_second"]["bid_add"] == 10
    assert result.summary["mean_event_size_shares"]["bid_add"] == 50


def test_invalid_quote_intervals_excluded_from_counts_and_exposure():
    records = initialized() + [
        record("A", 15, order_id=3),
        record("R", 30, side="N", order_id=0, size=0),
        record("A", 60, order_id=4),
        record("A", 90, side="A", order_id=5, price=101),
        finish(120),
    ]

    result = analyze_steps(replay_records(records), start=START,
                           end=START + timedelta(seconds=120), bin_minutes=1)

    assert result.summary["valid_exposure_seconds"] == 60
    assert result.summary["coverage_fraction"] == .5
    assert [b["exposure_seconds"] for b in result.bins] == [30, 30]
    assert result.summary["counts"]["bid_add"] == 1
    assert result.summary["excluded_arrivals"] == {"bid_add": 1, "ask_add": 1}
    assert result.summary["excluded_shares"] == {"bid_add": 10, "ask_add": 10}
    assert result.summary["shares"]["bid_add"] == 10
    assert result.summary["shares"]["ask_add"] == 0
    assert result.bins[0]["rates_per_second"]["bid_add"] == 1 / 30


def test_partial_exposure_split_across_seconds_and_time_bins():
    records = initialized() + [
        record("R", .25, side="N", order_id=0, size=0),
        record("A", .5, order_id=3),
        record("A", 1.75, side="A", order_id=4, price=101),
        record("A", 60, order_id=5),
        finish(90),
    ]

    result = analyze_steps(replay_records(records), start=START,
                           end=START + timedelta(seconds=90), bin_minutes=1)

    assert result.second_exposure_ns[:3].tolist() == [SECOND // 4, SECOND // 4, SECOND]
    assert [b["exposure_seconds"] for b in result.bins] == [58.5, 30]
    assert [b["counts"]["bid_add"] for b in result.bins] == [0, 1]
    assert result.bins[1]["rates_per_second"]["bid_add"] == 1 / 30
    assert [b["shares"]["bid_add"] for b in result.bins] == [0, 10]
    assert result.bins[1]["shares_per_second"]["bid_add"] == 10 / 30


@pytest.mark.parametrize("flags", [128 | 4, 128 | 8])
def test_incremental_quality_flags_fail_instead_of_silent_fitting(flags):
    records = initialized() + [record("A", 1, order_id=3, flags=flags), finish(5)]

    with pytest.raises(ValueError, match="Bad-book or bad-ts_recv"):
        analyze_steps(replay_records(records), start=START, end=START + timedelta(seconds=5))


def test_pre_window_clear_with_synthetic_timestamp_still_initializes_book():
    records = [record("R", -3, side="N", order_id=0, size=0, flags=128 | 8)]
    records += initialized() + [finish(5)]

    result = analyze_steps(replay_records(records), start=START, end=START + timedelta(seconds=5))

    assert result.summary["valid_exposure_seconds"] == 5
    assert not any(result.summary["counts"].values())
    assert not any(result.summary["shares"].values())
    assert all(value == 0 for value in result.summary["shares_per_second"].values())
    assert all(value is None for value in result.summary["mean_event_size_shares"].values())


def test_missing_tail_is_not_extrapolated_to_session_end():
    records = initialized() + [finish(3)]

    with pytest.raises(ValueError, match="reach session end"):
        analyze_steps(replay_records(records), start=START, end=START + timedelta(seconds=5))


def test_regressing_receive_timestamp_is_rejected():
    records = initialized() + [finish(2), finish(1), finish(5)]

    with pytest.raises(ValueError, match="Regressing ts_recv"):
        analyze_steps(replay_records(records), start=START, end=START + timedelta(seconds=5))


def test_early_close_clamps_an_explicit_analysis_end(tmp_path):
    manifest = tmp_path / "sessions.csv"
    manifest.write_text(
        "symbol,trading_date,timezone,market_open,market_close,analysis_start,analysis_end\n"
        "SPY,2026-11-27,America/New_York,09:30:00,13:00:00,09:45:00,13:00:00\n"
    )
    args = SimpleNamespace(date="2026-11-27", symbol="SPY", sessions=manifest,
                           start=None, end="15:45:00")

    start, end = resolve_session(args, {"data": {}})

    assert start.hour == 9 and start.minute == 45
    assert end.hour == 13 and end.minute == 0


def test_variable_event_sizes_are_averaged_per_arrival():
    records = initialized() + [
        record("A", .5, order_id=3, size=20),
        record("A", .75, order_id=4, size=80),
        finish(5),
    ]

    result = analyze_steps(replay_records(records), start=START, end=START + timedelta(seconds=5))

    assert result.second_counts[0, 0] == 2
    assert result.second_shares[0, 0] == 100
    assert result.summary["counts"]["bid_add"] == 2
    assert result.summary["shares"]["bid_add"] == 100
    assert result.summary["mean_event_size_shares"]["bid_add"] == 50
    assert result.summary["shares_per_second"]["bid_add"] == 20
    assert result.bins[0]["mean_event_size_shares"]["bid_add"] == 50


def test_execution_quantity_is_counted_once_not_again_as_a_cancel():
    records = initialized() + [
        record("T", 1, side="A", order_id=0, size=4, flags=0),
        record("F", 1, size=4, flags=0),
        record("C", 1, size=4),
        finish(5),
    ]

    result = analyze_steps(replay_records(records), start=START, end=START + timedelta(seconds=5))

    assert result.summary["counts"]["bid_execution"] == 1
    assert result.summary["shares"]["bid_execution"] == 4
    assert result.summary["shares_per_second"]["bid_execution"] == .8
    assert result.summary["counts"]["bid_cancel"] == 0
    assert result.summary["shares"]["bid_cancel"] == 0


def test_replacement_keeps_old_and_new_quantities_separate():
    records = initialized() + [
        record("C", 1, size=10, flags=0),
        record("A", 1, order_id=3, size=20),
        finish(5),
    ]

    result = analyze_steps(replay_records(records), start=START, end=START + timedelta(seconds=5))

    assert result.summary["counts"]["bid_cancel"] == 1
    assert result.summary["shares"]["bid_cancel"] == 10
    assert result.summary["counts"]["bid_add"] == 1
    assert result.summary["shares"]["bid_add"] == 20


def test_zero_exposure_has_no_share_rate_and_empty_stream_has_no_mean_size():
    records = initialized() + [
        record("R", 0, side="N", order_id=0, size=0),
        record("A", 60, order_id=3),
        record("A", 60, side="A", order_id=4, price=101),
        finish(120),
    ]

    result = analyze_steps(replay_records(records), start=START,
                           end=START + timedelta(seconds=120), bin_minutes=1)

    assert result.bins[0]["exposure_seconds"] == 0
    assert all(value is None for value in result.bins[0]["shares_per_second"].values())
    assert all(value is None for value in result.bins[0]["mean_event_size_shares"].values())
    assert all(value == 0 for value in result.bins[1]["shares_per_second"].values())
