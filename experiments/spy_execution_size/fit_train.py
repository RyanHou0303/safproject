"""Fit Hubert's SPY best-quote Hawkes and the trade-size extension on train dates."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import tempfile
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from saf.models import hawkes as hk

DECAYS = np.array([3000, 1000, 300, 100, 30, 10, 3, 1, 0.3], dtype=float)
TARGETS = ("bid_join", "ask_join", "bid_execution", "ask_execution",
           "bid_cancel", "ask_cancel", "bid_improve", "ask_improve")
EXEC = [TARGETS.index(x) for x in ("bid_execution", "ask_execution")]
MARKED_SOURCES = [s + "_small" if i in EXEC else s for i, s in enumerate(TARGETS)]
MARKED_SOURCES += [TARGETS[i] + "_large" for i in EXEC]
N_BINS, BIN_SECONDS = 24, 900
CAP, SEED = 25_000, 42


def train_dates(path):
    with path.open() as handle:
        dates = [r["trading_date"] for r in csv.DictReader(handle) if r["split"] == "train"]
    if len(dates) != 20 or dates != sorted(set(dates)):
        raise ValueError("Expected the twenty unique training dates in chronological order")
    return dates


def load_session(day, directory):
    origin = int(datetime.combine(datetime.fromisoformat(day).date(), time(9, 45),
                                  tzinfo=ZoneInfo("America/New_York")).timestamp()) * 10**9
    with np.load(directory / (day + ".npz"), allow_pickle=False) as e:
        if tuple(e["streams"]) != TARGETS:
            raise ValueError(f"{day}: unexpected stream order")
        return hk.Session(day, (e["time_ns"] - origin) / 1e9, e["dim"],
                          (e["intervals_ns"] - origin) / 1e9, TARGETS, origin, e["size"])


def measure_sizes(dates, directory):
    by_side = [[], []]
    for day in dates:
        with np.load(directory / (day + ".npz"), allow_pickle=False) as data:
            if tuple(data["streams"]) != TARGETS:
                raise ValueError(f"{day}: unexpected stream order")
            sizes, dims = data["size"], data["dim"]
            for parts, target in zip(by_side, EXEC):
                parts.append(sizes[dims == target])
    details = []
    for target, parts in zip(EXEC, by_side):
        shares = np.concatenate(parts)
        if shares.size == 0 or np.any(shares <= 0):
            raise ValueError("Execution sizes must be positive")
        cutoff = float(np.median(shares))
        details.append(dict(side=TARGETS[target], cutoff_shares=cutoff, events=len(shares),
                            small_count=int((shares <= cutoff).sum()), large_count=int((shares > cutoff).sum())))
    return details


def sample_rows(dims, rng):
    """Match _session_features' stratification and RNG calls in original stream order."""
    rows, weights = [], []
    for target in range(len(TARGETS)):
        candidates = np.flatnonzero(dims == target)
        n = len(candidates)
        if n > CAP:
            candidates = candidates[np.sort(rng.choice(n, CAP, replace=False))]
        rows.append(candidates)
        weights.append(np.full(len(candidates), n / len(candidates) if len(candidates) else 0.))
    rows = np.concatenate(rows)
    order = np.argsort(rows, kind="stable")
    return rows[order], np.concatenate(weights)[order]


def size_states(day, cutoffs, rows):
    """Four execution-source histories: small bid/ask, large bid/ask. Reset at quote gaps."""
    state = np.empty((len(rows), 4, len(DECAYS)), dtype=np.float32)
    comp = np.zeros((4, len(DECAYS)))
    for iv, (left, right) in enumerate(day.intervals):
        q_mask = np.flatnonzero(day.interval_id[rows] == iv)
        query = day.times[rows[q_mask]] - left
        for side_ix, (source_dim, cutoff) in enumerate(zip(EXEC, cutoffs)):
            mask = (day.dims == source_dim) & (day.interval_id == iv)
            src_times = day.times[mask]
            large = day.sizes[mask] > cutoff
            for shift, src in ((0, src_times[~large]), (2, src_times[large])):
                column = side_ix + shift
                t = src - left
                before = np.searchsorted(t, query, side="left")
                for k, beta in enumerate(DECAYS):
                    state[q_mask, column, k] = hk._source_states(t, query, beta, before)[1]
                    comp[column, k] += -np.expm1(-beta * (right - src)).sum()
    return state, comp


def write_features(dates, events_dir, tmp, marks):
    rng = np.random.default_rng(SEED)
    bins, weights = [[] for _ in TARGETS], [[] for _ in TARGETS]
    sizes = np.zeros(len(TARGETS), dtype=int)
    counts = np.zeros((len(TARGETS), N_BINS), dtype=np.int64)
    exposure = np.zeros(N_BINS)
    comp0, comp_splits = np.zeros((8, 9)), np.zeros((4, 9))
    cutoffs = [m["cutoff_shares"] for m in marks]
    by_day = []
    for day in dates:
        session = load_session(day, events_dir)
        # Collect unmodified features with Hubert's original sampling and precision.
        duplicate = copy.deepcopy(rng)
        reference = hk._session_features(session, DECAYS, BIN_SECONDS, N_BINS, CAP, rng)
        rows, w = sample_rows(session.dims, duplicate)
        np.testing.assert_array_equal(reference["weights"], w)
        np.testing.assert_array_equal(reference["dims"], session.dims[rows])
        np.testing.assert_array_equal(reference["bins"], hk._bins(session, BIN_SECONDS, N_BINS, rows))
        split_state, split_comp = size_states(session, cutoffs, rows)
        for offset, target in enumerate(EXEC):
            np.testing.assert_allclose(split_state[:, offset] + split_state[:, offset + 2],
                                       reference["features"][:, target], atol=3e-6, rtol=3e-6)
            np.testing.assert_allclose(split_comp[offset] + split_comp[offset+2],
                                       reference["compensator"][target], rtol=1e-9, atol=1e-7)
        counts += reference["counts"]
        exposure += reference["exposure"]
        comp0 += reference["compensator"]
        comp_splits += split_comp
        for i in range(len(TARGETS)):
            keep = reference["dims"] == i
            for suffix, states in (("base", reference["features"]), ("sizes", split_state)):
                with (tmp / f"{i}_{suffix}.bin").open("ab") as h:
                    states[keep].tofile(h)
            sizes[i] += keep.sum()
            weights[i].append(reference["weights"][keep])
            bins[i].append(reference["bins"][keep])
        by_day.append(dict(date=day, events=len(session.times), sampled_events=len(rows),
                           valid_seconds=session.valid_seconds))
        print(f"{day} features ready: {len(session.times):,} events; {len(rows):,} sampled", flush=True)
    comp_marked = np.concatenate((comp0.copy(), comp_splits[2:]))
    comp_marked[EXEC] = comp_splits[:2]
    return (sizes, [np.concatenate(x) for x in bins], [np.concatenate(x) for x in weights],
            counts, exposure, comp0, comp_marked, by_day)


def optimize_model(i, design, bins, weights, exposure, comp, counts, model):
    mu, a, meta = hk._fit_dim(bins.astype(np.int64), design, weights, exposure, comp.ravel(),
                               int(counts.sum()))
    if not meta["converged"]:
        mu, a, meta = hk._fit_dim(bins.astype(np.int64), design, weights, exposure, comp.ravel(),
                                   int(counts.sum()), tol=1e-13)
    msg = dict(target=TARGETS[i], model=model, n_events=int(counts.sum()), n_sampled=len(bins),
               train_loglik_nats=meta["ll"], converged=bool(meta["converged"]),
               iterations=int(meta["iterations"]), kkt=float(meta["kkt"]), message=meta["message"])
    print(f"{model} {TARGETS[i]}: KKT {msg['kkt']:.2g}, sampled loglik {msg['train_loglik_nats']:.4f}",
          flush=True)
    return mu, a.reshape(comp.shape), msg


def fit(args):
    dates = train_dates(args.split)
    marks = measure_sizes(dates, args.events)
    print("Train-only medians:", marks, flush=True)
    args.output.mkdir(exist_ok=True, parents=True)
    mu0, mu1 = np.zeros((8, N_BINS)), np.zeros((8, N_BINS))
    a0, a1 = np.zeros((8, 8, 9)), np.zeros((8, 10, 9))
    diagnostics = []
    with tempfile.TemporaryDirectory(prefix="hawkes_multiday_fit_", dir=args.scratch) as work:
        tmp = Path(work)
        (sizes, bins, weights, counts, exposure, comp0, comp1, by_day) = write_features(
            dates, args.events, tmp, marks)
        for i, name in enumerate(TARGETS):
            n = sizes[i]
            base = np.memmap(tmp / f"{i}_base.bin", mode="r", dtype="float32", shape=(n, 8, 9))
            split = np.memmap(tmp / f"{i}_sizes.bin", mode="r", dtype="float32", shape=(n, 4, 9))
            print(f"Fitting {name} ({n:,} rows)", flush=True)
            design = np.asarray(base.reshape(n, -1), dtype=float, order="C")
            mu0[i], a0[i], ordinary = optimize_model(
                i, design, bins[i], weights[i], exposure, comp0, counts[i], "baseline")
            del design
            marked = np.empty((n, 10, 9), dtype=float)
            marked[:, :8] = base
            marked[:, EXEC[0]] = split[:, 0]
            marked[:, EXEC[1]] = split[:, 1]
            marked[:, 8:] = split[:, 2:]
            mu1[i], a1[i], enlarged = optimize_model(
                i, marked.reshape(n, -1), bins[i], weights[i], exposure, comp1, counts[i], "marked")
            del base, split, marked
            if enlarged["train_loglik_nats"] < ordinary["train_loglik_nats"] - 1.0:
                raise ValueError(f"Marked objective below nested baseline on {name}")
            diagnostics.extend([ordinary, enlarged])
    if not all(r["converged"] for r in diagnostics):
        raise RuntimeError("Optimizer failed KKT convergence")
    with (args.output / "fit_diagnostics.csv").open("w", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=diagnostics[0])
        writer.writeheader()
        writer.writerows(diagnostics)
    meta = dict(train_dates=dates, marks=marks, per_day=by_day, target_streams=TARGETS,
                training_events=int(counts.sum()), training_sampled_events=int(sizes.sum()),
                valid_seconds=float(exposure.sum()), bin_exposure_seconds=exposure.tolist(), seed=SEED,
                cap_per_target_per_day=CAP, decays_per_second=DECAYS.tolist(),
                baseline_spectral_radius=float(max(abs(np.linalg.eigvals(a0.sum(axis=2))))),
                all_converged=True, max_kkt=max(r["kkt"] for r in diagnostics))
    (args.output / "training_summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    with tempfile.NamedTemporaryFile(dir=args.output, suffix=".npz", delete=False) as out:
        np.savez_compressed(out, mu_baseline=mu0, mu_marked=mu1, alpha_baseline=a0, alpha_marked=a1,
                            decays=DECAYS, execution_dims=EXEC, thresholds=[m["cutoff_shares"] for m in marks],
                            targets=TARGETS, marked_sources=MARKED_SOURCES, train_dates=dates,
                            bin_seconds=BIN_SECONDS)
    Path(out.name).replace(args.output / "fit_parameters.npz")
    print("Finished fitting and writing fit_parameters.npz", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=HERE / "events")
    parser.add_argument("--split", type=Path, default=HERE.parents[1] / "configs" / "spy_30d.csv")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--scratch", type=Path, help="Optional parent for temporary training design files")
    fit(parser.parse_args())
