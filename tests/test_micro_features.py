import numpy as np
import pytest

from saf.data.quote_changes import labels_from_changes
from saf.micro_features import ImbalanceCells, depletion_features, move_features

S = 1_000_000_000


def test_imbalance_cells_bins_zero_and_merges_sparse():
    raw = ImbalanceCells.raw_cell([-1.0, -0.1, 0.0, 0.1, 1.0, 0.5], [1, 1, 1, 2, 3, 5])
    assert list(raw % 11) == [0, 4, 10, 5, 9, 7] and list(raw // 11) == [0, 0, 0, 1, 2, 2]
    rng = np.random.default_rng(0)
    imb = rng.uniform(-1, 1, 20000)
    imb[:300] = 0.0                                    # "exactly 0" bin below the 500-row minimum
    spread = np.ones(20000)
    cells = ImbalanceCells(min_rows=500).fit(np.r_[imb, imb], np.r_[spread, spread + 1])
    zero_1t = cells.mapping[10]
    assert zero_1t != 10 and zero_1t in (4, 5)         # merged into a neighbour
    X = cells.transform([0.0, 0.95], [1, 1])
    assert X.shape[1] == len(cells.columns) and X.sum(1).max() <= 1


def test_depletion_features_use_past_seconds_only():
    shares = np.zeros((5, 4))
    shares[2, 2] = 100.0                               # 100 bid shares removed in second 2
    f = depletion_features(shares, bid_size=np.full(5, 100), ask_size=np.full(5, 100), windows=(1,))
    assert f["dep1"][2] == 0 and f["dep1"][3] == pytest.approx(0.5) and f["dep1"][4] == 0
    assert f["net1"][3] == pytest.approx(-0.5)


def test_move_features_last_direction_and_age():
    start = 10 * S
    ch = dict(t_ns=np.array([start - 5 * S, start + S // 2, start + 2 * S + 1]),
              bid_px=np.array([100, 101, 101]), ask_px=np.array([102, 103, 102]),
              start_ns=np.int64(start), end_ns=np.int64(start + 4 * S))
    f = move_features(ch, 4, spread_ticks=np.array([2, 2, 2, 1]))
    # second 0: last change at start-5s has no predecessor -> 0; second 1: up move at +0.5 s
    assert list(f["last_dir"]) == [0.0, 1.0, 1.0, -1.0]
    assert f["fresh_bid"][1] == 1 and f["fresh_ask"][3] == 1
    assert f["last_dir_x_1tick"][3] == -1.0


def test_labels_from_changes_match_simple_grid():
    start = 0
    ch = dict(t_ns=np.array([S // 2, 3 * S // 2]), bid_px=np.array([100, 101]), ask_px=np.array([102, 103]),
              start_ns=np.int64(start), end_ns=np.int64(3 * S))
    quote = np.array([[98, 1, 100, 1], [100, 1, 102, 1], [101, 1, 103, 1]])
    y, delay, cens = labels_from_changes(ch, quote, np.ones(3, bool))
    assert list(y) == [1, 1, -1] and delay[0] == pytest.approx(0.5) and cens[2]
