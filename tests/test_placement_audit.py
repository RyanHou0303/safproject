from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import databento as db
import pytest

from scripts.audit_placement import Ledger, audit
from saf.data.binning import _to_ns
from saf.data.replay import replay_records


def raw(action, oid, side="B", price=100, size=10):
    return SimpleNamespace(action=action, order_id=oid, side=side, price=price, size=size)


def test_independent_best_handles_partial_cancel_and_last_order_at_level():
    ledger = Ledger()
    for row in [raw("A", 1), raw("A", 2), raw("A", 3, price=99)]:
        ledger.apply(row)
    ledger.apply(raw("C", 1, size=5))
    ledger.apply(raw("C", 2))
    assert ledger.best("B") == 100
    ledger.apply(raw("C", 1, size=5))
    assert ledger.best("B") == 99
    ledger.apply(raw("R", 0))
    assert ledger.best("B") is None


def test_ledger_rejects_duplicate_live_ids_and_over_cancellation():
    ledger = Ledger()
    ledger.apply(raw("A", 1))
    with pytest.raises(ValueError, match="Duplicate"):
        ledger.apply(raw("A", 1))
    with pytest.raises(ValueError, match="Invalid reduction"):
        ledger.apply(raw("C", 1, size=11))


def test_audit_detects_wrong_reference_and_recomputes_distance_from_orders():
    start = datetime(2026, 10, 27, 13, 45, tzinfo=UTC)
    rows = []
    for offset, action, side, oid, price in [
        (-2, "A", "B", 1, 10000), (-1, "A", "A", 2, 10004),
        (1, "A", "B", 3, 9960), (5, "N", "N", 0, 0),
    ]:
        ts = _to_ns(start) + offset * 1_000_000_000
        rows.append(db.MBOMsg(publisher_id=2, instrument_id=15144, channel_id=0,
                             ts_event=ts, ts_recv=ts, ts_in_delta=0,
                             action=db.Action(action), side=db.Side(side), order_id=oid,
                             price=price * 10_000_000, size=10, flags=128, sequence=offset + 10))
    steps = list(replay_records(rows, capture_event_quotes=True))
    begin, end = _to_ns(start), _to_ns(start + timedelta(seconds=5))
    events, shares, report = audit(steps, begin, end)
    assert report["reference_or_classification_mismatches"] == 0
    assert events["bid_add"] == {400_000_000: 1}
    assert shares["bid_add"] == {400_000_000: 10}
    assert report["bands"]["bid_add/0.35_to_0.45"]["samples"][0]["reference_orders"][0]["order_id"] == 1
    steps[2].event_quotes_before[0] = {**steps[2].event_quotes_before[0], "bid_price": 99_990_000_000}
    _, _, report = audit(steps, begin, end)
    assert report["reference_or_classification_mismatches"] == 1
