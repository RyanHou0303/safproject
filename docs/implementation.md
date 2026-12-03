# Implementation details

Per-component status, test coverage, the event-stream contract, the raw data format, and the end-to-end workflow. For the module map see the [README](../README.md#repository-structure); for runnable examples see the [code guide](code_examples.md).

## Implementation progress

| Component | Current progress |
| --- | --- |
| Environment | `pyproject.toml` and `uv.lock` record dependencies, including Databento, PyYAML, pytest, and scikit-learn. Use uv to reproduce the environment. |
| Configuration | `configs/project.yaml` sets XNAS.ITCH/MBO, SPY and QQQ, session hours, paths, and seed. `src/saf/config.py` loads the configuration and resolves paths. Dates and sample size remain open. |
| Local ingestion | `src/saf/data/ingest.py` reads local DBN files, checks the MBO schema, yields MBO records in file order, and provides a preview command. Local SPY DBN files are available and real records have been read and replayed. |
| Basic order book | `src/saf/data/book.py` stores current resting orders by ID and aggregates displayed size by price in `bids` and `asks`. It handles additions, reductions, modifications, and resets. A quote is returned only at `F_LAST` with both sides present. Orders remain until their size reaches zero or the book is cleared. Explicit FIFO queue positions are not implemented. |
| Event classification | `src/saf/data/events.py` splits each complete `F_LAST` group into consecutive source-message sequence runs and converts them into six event streams. `T -> F -> C` and `F -> C` produce one execution, using the resting side from `F`. Replacements produce marked cancel/add legs only within the same source message. Snapshot-only groups produce no arrival events; mixed snapshot/incremental groups currently raise an error. |
| Replay orchestration | `src/saf/data/replay.py` maintains separate books and pending message lists for each `(publisher_id, instrument_id, channel_id)`. Every record reaches the book. At `F_LAST`, it classifies the group, clears that group's pending buffer, and yields a `ReplayStep` with raw records, classified events, and before/after quotes. It preserves input order and rejects unfinished groups at end of input. |
| Basic features | `src/saf/features.py` calculates best bid/ask sizes, spread and mid-price in dollars, and queue imbalance from one quote. Placement scripts extract pre-source-message distances with event/share weights, fit initial tails, and audit ordinary-add references against a separate live-order ledger. Time-of-day features, liquidity regimes, and formal tail validation remain to be added. |
| Labels | `src/saf/labels.py` assigns `y_up=1` for the next upward mid-price change, `0` for downward, and `None` when no usable outcome is observed. It also records `next_move_index`. Unchanged prices are skipped, and `None` quotes break valid intervals. Callers must supply one instrument/source/day at a time. |
| Logistic benchmark | `src/saf/models/imbalance.py` provides `fit_imbalance()` and `predict_up()`. It uses imbalance as its only predictor, skips missing training rows, and returns upward probabilities while preserving missing-row positions. Training-date selection and per-asset grouping belong to the caller. The runnable example uses synthetic quotes. |
| Poisson fitting core | `src/saf/models/poisson.py` estimates six rates per supplied time bin as event count divided by valid exposure seconds. It accepts already aggregated counts and exposure, retains both in the output, and distinguishes an observed zero count from zero exposure. Its runnable example uses manual synthetic counts. |
| Time-bin counts | `src/saf/data/binning.py` provides `bin_event_stream()`: classified events plus explicit timezone-aware start/end times produce six counts per time bin. Default width is 15 minutes; `bin_minutes` is configurable. Bins use `[left, right)`, preserve empty bins, and use `ts_recv` by default. It counts arrivals, not shares, and does not calculate valid exposure. |
| State-conditioned counts | `src/saf/data/state_events.py` provides `bin_events_by_state()`: replay steps produce `time bin -> (best bid shares, best ask shares) -> six counts`. It uses `quote_before`, skips missing pre-event quotes, and reuses `bin_event_stream()` for each state. States are exact share-size pairs, with no small/medium/large grouping. It buffers events in memory and is currently a small-sample prototype. |
| State exposure | `src/saf/data/queue_state.py` provides `QueueStateAccumulator`, which taps the replay stream and records exposure (ns) and arrivals at the best quote by 15-minute bin × spread group (1/2/3+ ticks) × best-bid size × best-ask size, on a fine logarithmic share grid. It uses the Poisson pipeline's observation mask: exposure follows the post-group quote, arrivals the pre-group quote. Eight streams: join, execution, cancel, and price-improving add, per side. `scripts/process_days.py` runs it inside `analyze_steps` for one or many days in parallel. |
| Event log (Hawkes input) | `src/saf/data/event_log.py` provides `EventLogger`, which writes one Parquet row per eligible event in the analysis window (same mask as the counts): `ts_recv`, F_LAST `group` (ties share it), six-stream and best-quote stream codes, signed distance from the pre-event best, size, replacement flag, and the pre-event spread and best sizes. It also records valid-observation intervals for the likelihood. Rows are written in chunks, so memory stays flat. **Tie policy (decided 2026-11-29):** Hawkes inputs keep one event per (F_LAST group, stream), merging same-stream events in a group into one with summed size and a merge count; `load_hawkes_events()` applies it and the raw rows stay unchanged. Different streams in one group stay separate, so an event may excite only strictly later events. |
| Day grid and placement | `src/saf/data/day_grid.py` provides `GridTap`, which taps the replay stream and records the quote prevailing at each 1-second grid time, the direction and delay of the next mid-price change (with censoring), per-second arrivals at the best quote, and the signed placement distance of every eligible addition. It uses the same observation mask as the counts. |
| Day processing | `scripts/process_days.py` replays each day once and writes every per-day input of the analysis notebook: `summary.json`, `time_bins.json`, `seconds.npz`, `grid.npz`, `placement.npz`, `queue_reactive.npz`, `events.parquet`, `events_meta.json`, and `process_summary.json`. A day fails unless state exposure and logged valid intervals equal the pipeline's valid exposure, logged six-stream counts equal the pipeline's counts, and logged best-quote counts and the grid's best-quote counts equal the queue-reactive counts. |
| Queue-reactive fitting | `src/saf/models/queue_reactive.py` loads and sums days, picks coarse size buckets with equal training exposure, fits `lambda = count / state exposure seconds` (states under a minimum exposure fall back to their spread group's pooled rate), and scores held-out days by Poisson log-likelihood against constant, time-of-day, and queue-reactive × time-of-day baselines. The analysis lives in `notebooks/01_spy_30d_analysis.ipynb`. |
| Hawkes model | `src/saf/models/hawkes.py`: dimensions are (instrument, stream) pairs, so one or several instruments fit jointly; `load_session()` merges instruments for a date and intersects their valid intervals. Intensity `mu[i, tod bin] + sum_jk alpha_ijk beta_k exp(-beta_k (t - s))` with fixed decay sets; `alpha` is the kernel integral (branching ratio). Strictly causal (same-timestamp events do not excite each other); history resets at each valid interval. With decays fixed the likelihood is concave and separates by target, solved with EM + L-BFGS-B under nonnegativity; the event term uses a stratified, inverse-probability-weighted sample per dimension, the compensator is exact. `evaluate()` gives exact held-out log-likelihood and time-rescaling residuals; `poisson_tod()` is the alpha = 0 special case; `simulate()` is Ogata thinning. Stability is reported (spectral radius), not enforced. |
| Existing tests | **121 passing synthetic cases:** 3 book tests, 25 event tests, 6 replay tests, 7 binning cases, 13 Poisson pipeline cases, 10 placement-distance cases, 14 tail-fit cases, 3 placement-audit cases, 7 queue-reactive cases (state keys, exposure splitting, counting at the best, masks, rate fitting and fallback, bucketing, evaluation), 9 event-log cases (columns and codes, chunked writes, agreement with queue-reactive counts, valid intervals across gaps, empty windows, tie collapsing, selection, day loading, ties split across Parquet row groups), 11 Hawkes cases (excitation recursion vs. direct sums with ties and long gaps, log-likelihood and residuals vs. an independent quadrature computation, Poisson special case, interval intersection, recovery of simulated parameters, zero excitation on Poisson data, subsampled vs. full fits, decay subsets and save/load, multi-instrument loading), 3 day-grid cases (grid quotes and censored labels, placement distances and best-quote counts that match the queue-reactive population, empty days), and 10 next-move simulation cases (single-stream outcomes, no improvement at a 1-tick spread, partial removals, competing-rate probabilities and delays, queue-bucket rates, Hawkes without excitation matching Poisson, history-driven Hawkes forecasts, strictly-past excitation with interval resets, reproducibility across workers with failure flags, raw vs. merged size draws). Placement tests cover share weighting, full replacement sizes, skipped quantities, and detection of incorrect pre-message quotes. Tail tests check discrete normalization, known-parameter recovery, shared support, cutoff weights, and invalid inputs. Pipeline coverage includes valid exposure, zero-count seconds, partial-second/bin boundaries, quality flags, early closes, incomplete coverage, variable event sizes, single-counted execution quantities, replacement quantities, and zero-exposure share rates. |

Automated tests use hand-built messages or synthetic examples. Real-data results come from the one-day pipeline and the 30-day notebook (held-out validation days for the arrival models, the logistic benchmark, and the simulated next-move forecasts). Independent reconstruction validation against provider quotes remains pending. State-conditioned counting has been checked with the runnable example in the code guide, but has no dedicated test file. Features, labels, and model helpers also lack dedicated test files.

## Event streams and the remaining data contract

| Operation | Bid resting side | Ask resting side |
| --- | --- | --- |
| Addition | `bid_add` | `ask_add` |
| Execution | `bid_execution` | `ask_execution` |
| Cancellation | `bid_cancel` | `ask_cancel` |

A partial execution or cancellation counts as one event with its quantity in `size`. These names identify the operation and book side, not the price level. The current classifier does not restrict events to the best bid or best ask. Before fitting arrival models for a best-queue simulator, define eligible price levels, treatment of price-improving additions, and replacement handling. Use the same selection policy for Poisson, queue-reactive, and Hawkes inputs.

**Remaining connections and work:**

- The one-day pipeline connects time-bin counts to a group-level quote observation mask and valid exposure. Extend the shared contract to multi-day and state-conditioned estimation. Count classified events, not individual `T/F/C` records; include observed time with no arrivals and use matching eligibility rules for counts and exposure. The standalone counters do not automatically apply every validity rule.
- Fix the model clock (`ts_recv` or `ts_event`), event-selection policy, dates, and chronological split. Replay itself does not sort by sequence or timestamp. Diagnose timestamp and sequence issues without silently reordering book updates.
- Implement reconstruction validation and Parquet storage, then verify a small real instrument-day with correct book initialization. Extend coverage for modification edge cases and snapshot transitions.
- Add placement-distance analysis, liquidity regimes, and a common forecast grid. The current label prototype works on the supplied quote sequence; it does not construct that grid.
- Implement queue-reactive estimation, six-dimensional Hawkes fitting/diagnostics, the shared queue simulator, evaluation, and reporting. Poisson rates alone do not produce mid-price forecasts.

## What the Databento data looks like

We plan to use dataset **`XNAS.ITCH`**, schema **`mbo`** (market by order). Each record describes an event affecting an individual order or reporting a trade. Replaying these records produces the order book, best bid/ask, and queue sizes needed by the models. We can retain the original compressed DBN files (`.dbn.zst`) and convert the required observations to Parquet later. See the [official MBO schema](https://databento.com/docs/schemas/mbo).

The following **illustrative values** show how the records are organized. Prices are displayed in dollars and only selected fields are shown for readability; this is not downloaded market data. Times are UTC on January 2, 2025.

| Time | Sequence | Order ID | Action | Side | Price ($) | Size | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 14:45:00.000 | 1 | 1001 | A | B | 100.00 | 10 | 128 |
| 14:45:00.100 | 2 | 2001 | A | A | 100.02 | 12 | 128 |
| 14:45:00.200 | 3 | 0 | T | A | 100.00 | 4 | 0 |
| 14:45:00.200 | 3 | 1001 | F | B | 100.00 | 4 | 0 |
| 14:45:00.200 | 3 | 1001 | C | B | 100.00 | 4 | 128 |
| 14:45:00.300 | 4 | 2001 | C | A | 100.02 | 2 | 128 |

Read the example as follows:

1. A buy order adds 10 shares at 100.00; a sell order adds 12 shares at 100.02.
2. Sequence 3 reports an execution of 4 shares against buy order 1001. `T` is the trade print, `F` identifies the resting order that was filled, and `C` removes its shares. Apply the reduction once, leaving 6 bid shares. This is an execution, not an additional cancellation arrival.
3. Sequence 4 is a regular cancellation of 2 sell shares, leaving 10 ask shares.

For Nasdaq, normalized records from the same source message share a sequence. A displayed execution normally produces `T -> F -> C`; a non-printable execution may omit `T`. Replacing an order produces `C` for the old order followed by `A` for the new one. See the [Nasdaq normalization rules](https://databento.com/docs/datasets/xnas-itch).

The first addition above can be represented with the full field set below, keeping timestamps and prices in their raw integer units:

```json
{
  "ts_recv": 1735829100000001000,
  "ts_event": 1735829100000000000,
  "rtype": 160,
  "publisher_id": 2,
  "instrument_id": 12345,
  "action": "A",
  "side": "B",
  "price": 100000000000,
  "size": 10,
  "channel_id": 0,
  "order_id": 1001,
  "flags": 128,
  "ts_in_delta": 1000,
  "sequence": 1
}
```

The fields we need to understand first are:

| Field | Meaning for our project |
| --- | --- |
| `ts_event`, `ts_recv` | Exchange and capture timestamps, in Unix nanoseconds. Keep them as integers. |
| `instrument_id` | Numeric instrument identifier; use symbol-mapping metadata to associate it with a ticker. |
| `order_id` | Identifier used to track a resting order through its lifetime. Keep it as an unsigned 64-bit integer. |
| `action` | `A`: add; `C`: cancel/reduce; `R`: clear book; `T`: trade; `F`: fill; `M`: modify; `N`: no mutation. |
| `side` | `B`: bid/buy; `A`: ask/sell; `N`: unspecified. A trade reports the aggressor side; a fill reports the resting side. |
| `price` | Fixed-point integer: divide by `1e9` for dollars. `100000000000` means 100.00. |
| `size` | Quantity associated with the record; for a cancellation, the shares to remove. |
| `sequence` | Source-message sequence, useful for preserving order and linking execution-related records. |
| `flags` | Bit field. Bit 128 (`F_LAST`) marks the last record of an event for that instrument. Inspect book state after this boundary. |
| Other fields | Preserve `rtype`, `publisher_id`, `channel_id`, and `ts_in_delta` as source metadata. |

Price/timestamp formatting can differ between DBN and readable CSV/JSON exports. Confirm the chosen export settings rather than assuming every CSV uses the integer representation shown here. Follow the [provider field conventions](https://databento.com/docs/conventions/common-fields-enums-types).

This tells us what the team needs to develop:

| Planned component | Input | Output |
| --- | --- | --- |
| Ingestion and book replay | Ordered MBO records plus instrument metadata | Validated orders, best quotes, and displayed queue sizes |
| Event classification | Linked additions, fills, and reductions | Six streams: additions, executions, and cancellations on each resting side |
| Features and labels | Reconstructed book states | Spread, imbalance, placement distances, and direction of the next mid-price move |
| Model fitting and simulation | Those streams, states, features, and labels | Fitted arrival models and comparable prediction probabilities |

Ingestion, basic replay, event classification, feature/label helpers, and model prototypes now exist. The progress table above records their current limits; validated datasets, integrated forecasts, and final research outputs remain to be developed.

The main questions are:

1. How do placement-distance tails differ by instrument, book side, and week?
2. How much does state dependence improve on time-of-day Poisson rates?
3. Does Hawkes excitation add predictive value after controlling for seasonality and queue imbalance?
4. How do these differences change with relative tick size and liquidity regime, particularly near regime transitions?

The prediction target is a Nasdaq venue mid-price change. A claim about detecting major risk events would require an additional, explicitly defined event label; next-move prediction alone does not establish that result.

## End-to-end workflow

Green nodes are implemented prototypes; gray nodes are pending components. Arrows show data dependencies, including connections that still need orchestration. The arrival models, simulator, and evaluation run end to end in the 30-day notebook; scripts for the full pipeline remain to be written.

```mermaid
flowchart TD
    Raw["Local MBO records<br/>Real-data validation pending"] --> Ingest["ingest.py<br/>Read records in file order"]
    Ingest --> Replay["replay.py<br/>Group and dispatch by source"]
    Replay --> Book["book.py<br/>Current orders, price levels, before/after quotes"]
    Replay --> Events["events.py<br/>Six classified event streams"]

    Book --> Features["features.py<br/>Basic quote features X"]
    Book --> Labels["labels.py<br/>Next-mid-price-move targets y"]
    Features --> Logistic["models/imbalance.py<br/>Logistic fit and upward probabilities"]
    Labels -->|Training targets| Logistic

    Events --> Binning["binning.py<br/>Six counts per time bin"]
    Replay --> StateCounts["state_events.py<br/>Time bin + pre-event queue state counts"]
    StateCounts -->|Reuses| Binning
    Replay --> Exposure["Valid exposure and state dwell times<br/>Prototype"]
    Binning --> Poisson["models/poisson.py<br/>Six rates from counts / exposure"]
    Exposure -.-> Poisson
    StateCounts --> QR["Queue-reactive rate estimation<br/>Prototype"]
    Exposure -.-> QR
    Events --> Hawkes["Hawkes fitting and diagnostics<br/>Prototype"]
    Poisson --> Simulator["simulation/next_move.py<br/>Shared best-queue simulator"]
    QR --> Simulator
    Hawkes --> Simulator
    Book -->|Initial queue state| Simulator

    Features --> Regimes["Liquidity regimes<br/>Pending"]
    Logistic --> Evaluation["Common forecast evaluation<br/>Brier, log loss, calibration, block bootstrap, HAC test<br/>Notebook prototype"]
    Simulator --> Evaluation
    Labels -->|Observed outcomes| Evaluation
    Regimes --> Evaluation

    Book --> Tails["Placement distances and tail comparisons<br/>Prototype"]
    Events --> Tails
    Book --> Validation["Reconstruction validation and Parquet storage<br/>Pending"]
    Events --> Validation
    Tails --> Report["Figures, report, presentation<br/>Draft and final paper in progress"]
    Evaluation --> Report

    classDef prototype fill:#dcfce7,stroke:#16a34a,color:#14532d;
    classDef pending fill:#f3f4f6,stroke:#9ca3af,color:#374151;
    class Ingest,Replay,Book,Events,Features,Labels,Logistic,Poisson,Binning,StateCounts,Hawkes,Exposure,QR,Simulator,Evaluation,Tails prototype;
    class Raw,Regimes,Validation,Report pending;
```

Start with **one instrument and one training day**. After reconstruction passes its checks, expand to a small pilot with separate training and validation subsets drawn from their respective full-sample splits. Keep test days outside the pilot, then process the full sample. Model development can proceed in parallel once the data interfaces and a small fixture are stable.

After the fixture and schema are frozen, tail analysis, baseline fitting, and Hawkes fitting can use the same processed data. Simulator development starts with synthetic rates and queues; evaluation starts with synthetic prediction tables. Integrate these components on the pilot before full-data fitting.
