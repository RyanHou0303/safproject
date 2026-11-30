"""Score the two frozen models on every team validation date and verify both scores."""
import argparse
import csv
import ctypes as ct
import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from saf.models import hawkes as hk

ADDS = {"bid_join", "ask_join", "bid_improve", "ask_improve"}


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def compile_scorer(tmp):
    shared = Path(tmp) / "score_validation.so"
    subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC", str(HERE / "score_validation.cpp"),
                    "-o", str(shared)], check=True)
    fn = ct.CDLL(str(shared)).score_day
    def array(type_name):
        return np.ctypeslib.ndpointer(dtype=np.dtype(type_name), flags="C_CONTIGUOUS")
    i32, i64, f64 = array("int32"), array("int64"), array("float64")
    fn.argtypes = [ct.c_int64, i64, i32, i32, ct.c_int, ct.c_int, ct.c_int, f64,
                   ct.c_int, ct.c_int64, f64, f64, ct.c_int, i64, f64, f64, f64]
    fn.restype = ct.c_int
    return fn


def score(fn, time, target, source, decays, bin_ns, mu, alpha, intervals):
    _, d, j, k = alpha.shape
    n_bins = mu.shape[2]
    assert mu.shape[:2] == (2, d) and alpha.shape[0] == 2 and len(decays) == k
    assert len(time) == len(target) == len(source) and len(intervals) > 0
    assert np.all(np.diff(time) >= 0)
    assert np.all((target >= 0) & (target < d)) and np.all((source >= 0) & (source < j))
    assert np.all(intervals[:, 0] >= 0) and np.all(intervals[:, 1] <= n_bins * bin_ns)
    assert np.all(intervals[:, 1] > intervals[:, 0]) and np.all(intervals[:-1, 1] <= intervals[1:, 0])
    counts, event_terms, integrals = np.zeros(d), np.zeros((2, d)), np.zeros((2, d))
    i64 = lambda x: np.ascontiguousarray(x, dtype="int64")
    i32 = lambda x: np.ascontiguousarray(x, dtype="int32")
    f64 = lambda x: np.ascontiguousarray(x, dtype="float64")
    code = fn(len(time), i64(time), i32(target), i32(source), d, j, k, f64(decays),
              n_bins, bin_ns, f64(mu), f64(alpha), len(intervals), i64(intervals),
              counts, event_terms, integrals)
    if code:
        raise ValueError(f"Invalid session or nonpositive intensity (scorer condition {code})")
    return counts.astype(np.int64), event_terms, integrals


def fixture(fn):
    # Exact bin-edge events, ties, an interval gap, and interrupted exposure within bins.
    t = np.array([100_000_000, 1_000_000_000, 1_000_000_000, 1_200_000_000,
                  2_000_000_000, 2_100_000_000, 3_000_000_000], dtype=np.int64)
    target = np.array([0, 1, 0, 1, 1, 0, 0])
    source = np.array([0, 2, 0, 1, 2, 0, 0])
    iv = np.array([[0, 1_300_000_000], [1_700_000_000, 3_000_000_000]], dtype=np.int64)
    beta = np.array([3.1, 0.6])
    mu = np.linspace(0.2, 1.4, 12).reshape(2, 2, 3)
    alpha = np.linspace(0.01, 0.9, 24).reshape(2, 2, 3, 2)
    count, observed, integral = score(fn, t, target, source, beta, 10**9, mu, alpha, iv)
    np.testing.assert_array_equal(count, np.bincount(target))
    expected_log, expected_integral = np.zeros((2, 2)), np.zeros((2, 2))
    for left, right in iv:
        for b in range(3):
            overlap = max(0, min(right, (b + 1) * 10**9) - max(left, b * 10**9)) / 1e9
            expected_integral += mu[:, :, b] * overlap
        for p in np.flatnonzero((t > left) & (t <= right)):
            prior = np.flatnonzero((t > left) & (t < t[p]))
            rate = mu[:, target[p], (t[p] - 1) // 10**9].copy()
            for q in prior:
                rate += (alpha[:, target[p], source[q]] * beta * np.exp(-beta * ((t[p]-t[q])/1e9))).sum(1)
            expected_log[:, target[p]] += np.log(rate)
            tail = -np.expm1(-beta * ((right - t[p])/1e9))
            expected_integral += (alpha[:, :, source[p]] * tail).sum(2)
    err = max(np.abs(observed - expected_log).max(), np.abs(integral - expected_integral).max())
    assert err < 1e-12
    return float(err)


def load_day(directory, day, params):
    origin = int(datetime.fromisoformat(day + "T09:45:00")
                 .replace(tzinfo=ZoneInfo("America/New_York")).timestamp()) * 10**9
    with np.load(directory / "events" / f"{day}.npz", allow_pickle=False) as events:
        time, target = events["time_ns"] - origin, events["dim"]
        size, intervals = events["size"], events["intervals_ns"] - origin
        names = tuple(map(str, events["streams"]))
    assert names == tuple(params["targets"])
    marked = target.copy()
    for offset, (dim, cutoff) in enumerate(zip(params["execution_dims"], params["thresholds"], strict=True)):
        assert names[dim].endswith("_execution")
        marked[(target == dim) & (size > cutoff)] = len(names) + offset
    return origin, time, target, marked, intervals, names


def score_with_reference(day, data, p):
    origin, t, target, marked, iv, names = data
    beta, bin_seconds = p["decays"], float(p["bin_seconds"])
    ts, intervals = t / 1.e9, iv / 1.e9
    ordinary = hk.Session(day, ts, target, intervals, names, origin)
    base = hk.HawkesModel(names, beta, p["mu_baseline"], p["alpha_baseline"], bin_seconds)
    ll0 = hk.score({"base": base}, ordinary)["loglik"]["base"].to_numpy()
    # Lift the ten marked sources to a square ten-target model only for verification.
    # Set each small/large auxiliary target rate to half the fitted execution rate.
    # Summing those two scores and adding N_execution*log(2) gives the eight-target score.
    source_names = tuple(map(str, p["marked_sources"]))
    d = len(names)
    rows = np.r_[np.arange(d), p["execution_dims"]]
    factors = np.ones(len(rows))
    factors[np.r_[p["execution_dims"], np.arange(d, len(rows))]] = 0.5
    lifted = hk.HawkesModel(source_names, beta, p["mu_marked"][rows] * factors[:, None],
                            p["alpha_marked"][rows] * factors[:, None, None], bin_seconds)
    marked_session = hk.Session(day, ts, marked, intervals, source_names, origin)
    score10 = hk.score({"marked": lifted}, marked_session)["loglik"]["marked"].to_numpy()
    counts8 = np.bincount(target, minlength=d)
    ll1 = score10[:d].copy()
    for j, i in enumerate(p["execution_dims"]):
        ll1[i] += score10[d + j] + counts8[i] * np.log(2)
    return np.array([ll0, ll1])


def evaluate(directory, split_path, fn, fixture_error):
    with split_path.open() as handle:
        split = list(csv.DictReader(handle))
    days = [r["trading_date"] for r in split if r["split"] == "validation"]
    train = [r["trading_date"] for r in split if r["split"] == "train"]
    assert len(set(days)) == 5 and len(set(train)) == 20 and not (set(train) & set(days))
    with np.load(directory / "fit_parameters.npz", allow_pickle=False) as params:
        p = dict(params)
    assert list(map(str, p["train_dates"])) == train
    d = len(p["targets"])
    copy_index = np.r_[np.arange(d), p["execution_dims"]]
    alpha = np.stack([p["alpha_baseline"][:, copy_index, :], p["alpha_marked"]])
    mu = np.stack([p["mu_baseline"], p["mu_marked"]])
    duration = int(p["bin_seconds"]) * 10**9
    assert mu.shape == (2, 8, 24) and int(p["bin_seconds"]) == 900
    daily, target_rows, verification = [], [], []
    for day in days:
        data = load_day(directory, day, p)
        _, time, target, marked, intervals, names = data
        counts, terms, integrals = score(fn, time, target, marked, p["decays"], duration, mu, alpha, intervals)
        ll = terms - integrals
        np.testing.assert_array_equal(counts, np.bincount(target, minlength=d))
        seconds = float((intervals[:, 1] - intervals[:, 0]).sum() / 1e9)
        sums = {"trading_date":day, "valid_seconds":seconds}
        for label, mask in [("add", [n in ADDS for n in names]),
                            ("bid_add", [n in ADDS and n.startswith("bid_") for n in names]),
                            ("ask_add", [n in ADDS and n.startswith("ask_") for n in names]),
                            ("cancel",[n.endswith("_cancel") for n in names]),
                            ("execution", [n.endswith("_execution") for n in names]),
                            ("all", np.ones(d, dtype=bool))]:
            selected = int(counts[mask].sum())
            baseline, adjusted = ll[:, mask].sum(1)
            change = adjusted - baseline
            sums.update({f"{label}_events":selected, f"{label}_baseline_nats":baseline,
                         f"{label}_marked_nats":adjusted, f"{label}_gain_nats":change,
                         f"{label}_gain_per_event":change/selected if selected else None,
                         f"{label}_gain_per_second":change/seconds})
        daily.append(sums)
        for i, stream in enumerate(names):
            row = {"trading_date":day,"target":stream,"valid_seconds":seconds,"events":int(counts[i])}
            for idx, model in enumerate(["baseline","marked"]):
                row.update({f"{model}_log_rate_sum":terms[idx,i], f"{model}_integral":integrals[idx,i],
                            f"{model}_nats":ll[idx,i]})
            row["gain_nats"] = ll[1,i]-ll[0,i]
            target_rows.append(row)
        print(f"{day} additions {sums['add_events']:,}, gain {sums['add_gain_nats']:+.3f} nats", flush=True)
    write_csv(directory / "validation_daily.csv", daily)
    write_csv(directory / "validation_by_target.csv", target_rows)
    # Independent vectorized implementation and compensator on all validation dates.
    for day in days:
        data = load_day(directory, day, p)
        audited = score_with_reference(day, data, p)
        local = np.array([[r[f"{m}_nats"] for r in target_rows if r["trading_date"] == day]
                          for m in ["baseline","marked"]])
        errors = np.max(np.abs(audited-local), axis=1)
        verification.append({"trading_date":day, "baseline_max_abs_disagreement_nats":float(errors[0]),
                             "marked_max_abs_disagreement_nats":float(errors[1])})
        print(f"{day} reference max abs discrepancies {errors.tolist()}", flush=True)
    max_error = max(max(row["baseline_max_abs_disagreement_nats"], row["marked_max_abs_disagreement_nats"])
                    for row in verification)
    audit = {"fixture_max_abs_error":fixture_error, "dates":verification, "score_cells_checked":len(days)*d*2,
             "tolerance_nats":1e-3, "maximum_absolute_disagreement_nats":max_error, "passed":bool(max_error<1e-3)}
    (directory / "validation_score_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if not audit["passed"]:
        raise ValueError("Independent reference likelihood check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--split", type=Path, default=HERE.parents[1] / "configs" / "spy_30d.csv")
    parser.add_argument("--fixture-only", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="hawkes_validation_score_") as tmp:
        scorer = compile_scorer(tmp)
        err = fixture(scorer)
        if args.fixture_only:
            print(f"Independent pairwise fixture max abs error {err:.3g}")
        else:
            evaluate(args.directory, args.split, scorer, err)
