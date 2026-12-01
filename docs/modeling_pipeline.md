# Modeling pipeline

This page describes the whole modeling workflow, from raw Nasdaq messages to scored next-move forecasts, and which days each step uses. The same pipeline runs separately for each instrument (SPY, NVDA, KO) with identical settings; a comparison layer then reads the per-symbol results. Back to the [README](../README.md). Results are in [results_cross_asset_30d.md](results_cross_asset_30d.md) and [results_spy_30d.md](results_spy_30d.md); class-level details are in the [code guide](code_examples.md) and [implementation details](implementation.md).

## Overview

```text
 raw MBO messages (one .dbn.zst per UTC day)
   │  1. replay and classify                      scripts/process_days.py
   ▼
 per-day processed files: event log, state exposure and counts, 1-second grid with next-move labels
   │
   ├─ 2. labels and forecast points              grid.npz (every second: book, next-move direction)
   │
   ├─ 3. benchmark: logistic regression           fit on training days → P(up) directly
   │
   ├─ 4. arrival models (fit on training days)
   │      Poisson time of day · queue-reactive × time of day · multivariate Hawkes
   │      scored on validation days by exact held-out likelihood          → Result 1
   │
   ├─ 5. shared queue simulator: each arrival model → P(up) by Monte Carlo
   │
   └─ 6. forecast evaluation on common validation points                  → Result 2
          log loss, Brier, AUC, calibration, paired gains vs. the benchmark

 7. cross-asset layer: same pipeline per symbol, comparison notebook, joint Hawkes model
 8. final run: frozen choices scored once on the test days (pending)
```

## Data split and what each step may use

The same 30 sessions (2026-10-16 to 2026-11-27, 09:45–15:45 New York time; 11-27 closes at 13:00) are used for every symbol, split chronologically in `configs/spy_30d.csv`:

| Split | Days | Used for |
|---|---|---|
| Training | 20 (10-16 to 11-12) | Every fitted quantity: rates, queue-size buckets, Hawkes parameters, logistic coefficients, feature scaling, simulator size draws |
| Validation | 5 (11-13 to 11-19) | (a) choices: Hawkes decay set, bucket-count sensitivity; (b) all scores reported so far: arrival-model likelihoods and next-move forecasts |
| Test | 5 (11-20 to 11-27) | Nothing yet. Scored once after every choice is frozen (section 8) |

The validation days both choose the Hawkes decay set and score the forecasts, so validation forecast scores are slightly optimistic for Hawkes. That is why the test run matters.

## 1. Data and book reconstruction

**Input.** Databento Nasdaq TotalView-ITCH market-by-order data, one UTC-dated file per day, in `data/raw/XNAS.ITCH/<SYMBOL>/`. Session hours come from `data/metadata/databento/<SYMBOL>_MBO_*/sessions.csv`.

**Replay** (`scripts/process_days.py`, one process per day). For each day:

1. Read every message in file order (`saf.data.ingest`), starting from the file's opening snapshot so the book is initialized. Replay does not re-sort by timestamp.
2. Apply each message to the order book (`saf.data.book`): resting orders by ID and displayed size per price level. The best bid and ask come from heaps, so they cost O(log levels).
3. When an exchange message group completes (`F_LAST` flag), classify its messages into research events (`saf.data.events`, `saf.data.replay`):
   - **Six all-level streams:** add, execution and cancel, per side. A trade, fill and cancel sequence (`T → F → C`) counts as one execution on the resting side. A replacement becomes a cancel leg and an add leg.
   - **Eight best-quote streams**, measured against the quote before the group: *join* (add at the same-side best), *improve* (add inside the spread, creating a new best), *execution* and *cancel* at the same-side best. Events at deeper levels, and sweep fills beyond the best price, are not best-quote events.
4. **Observation mask.** A group counts only if the quote before it is valid (both sides present, bid below ask) and it contains no snapshot or reset. Valid exposure is the time during which the post-group quote stays valid. Counts and exposure use the same mask and are clipped to the analysis window.

**Outputs** per day, in `data/processed/<symbol>_30d/<SYMBOL>_<date>/`, all from the same replay:

| File | Content | Used by |
|---|---|---|
| `seconds.npz`, `time_bins.json`, `summary.json` | Per-second counts of the six streams (all levels and at the best), valid exposure, day totals | Poisson model, dispersion, logistic flow features |
| `queue_reactive.npz` | Exposure (ns) and best-quote counts by 15-minute bin × spread group × best-bid size × best-ask size, on a fine share grid | Queue-reactive model, simulator rates |
| `events.parquet`, `events_meta.json` | One row per event: time, exchange group, stream codes, distance from the best, size, book state before the event; valid intervals | Hawkes model, simulator size draws and Hawkes start states |
| `grid.npz` | The quote at every grid second, the next-move label, delay and censoring | Labels, forecast points, start states |
| `placement.npz` | Distance from the best of every addition | Placement-tail study (not part of the forecasting pipeline) |

**Cross-checks.** A day fails unless state exposure and logged valid intervals equal the pipeline's valid exposure, logged event counts equal the pipeline's counts, and best-quote counts agree between the event log, the queue-state counts and the grid. All 90 symbol-days pass, with 100% valid-quote coverage.

## 2. Labels and forecast points

For each second t of the analysis window (`saf.data.day_grid`):

- **Quote at t:** the post-group quote of the last complete group strictly before t.
- **Label:** y = 1 if the first later mid-price change is up, 0 if down. Unchanged mids are skipped.
- **Delay:** the time from t to that change.
- **Censored** if the quote at t is invalid, the quote becomes invalid before the next change, or no change occurs before the window ends.

**Eligible points** (`design()` in the notebooks): a valid quote, not censored, and at least 10 seconds into the window, so recent-flow features exist. This gives about 108,000 eligible validation points per symbol. The logistic models are scored on all of them. The forecast comparison (section 6) uses a random sample of 4,000 per validation day (20,000 per symbol, seed 7), the same points for every model.

## 3. Benchmark: logistic regression

Logistic regression for P(next move up) at each grid second, fitted on all eligible training points (scikit-learn, L2 with C = 1, features standardized with training mean and standard deviation):

| Model | Features |
|---|---|
| `base_rate` | None: the training up-frequency |
| `imbalance` | Queue imbalance (bid − ask)/(bid + ask) at t. **This is the benchmark.** |
| `imbalance_context` | + spread group (1 / 2 / 3+ ticks), imbalance × wide spread, log depth, 15-minute time-of-day bin |
| `imbalance_context_flow` | + recent best-quote order flow: counts per stream over the past 1 s and 10 s, and order-flow imbalance |

The logistic models produce probabilities directly; they do not use the simulator.

## 4. Arrival models

All three models describe the timing of the eight best-quote streams. They are fitted on training days only, then scored on validation days by exact held-out log-likelihood (Result 1).

### 4a. Poisson, time of day

- One rate per stream and 15-minute window: λ = count / valid exposure seconds, pooled over training days.
- Held-out score: the Poisson log-likelihood of each validation window's count given its exposure, compared with a constant rate per stream.

### 4b. Queue-reactive × time of day

- **State:** spread group (1, 2, 3+ ticks) × best-bid size bucket × best-ask size bucket.
- **Buckets:** 8 per side requested, built from a fine share grid so that each has roughly equal training exposure. Ties merge some edges, giving 7 per side for SPY (147 states in all).
- **Rate per state:** λ(state, stream) = count credited to the state just before each event / time the book spent in that state. Time with no events counts.
- **Sparse states:** a state with under 60 training seconds falls back to its spread group's pooled rate. None needed it in the final fits.
- **Time of day:** the forecast model multiplies each stream's state rate by a training time-of-day factor (time-of-day rate / overall rate).
- **Sensitivity:** 2, 4, 8, 12 and 16 buckets per side are compared on validation likelihood (a check, not a selection).

### 4c. Multivariate Hawkes

One dimension per stream (8 per instrument; dimensions are named `<SYMBOL>:<stream>`). For dimension i:

λᵢ(t) = μᵢ,b(t) + Σⱼ Σₖ αᵢⱼₖ · βₖ · Σ over j-events s < t of exp(−βₖ (t − s))

- **Baseline:** μ is piecewise constant over the 24 time-of-day bins, so α = 0 is exactly the Poisson time-of-day model and the two likelihoods are directly comparable.
- **Kernel:** a sum of exponentials with fixed decays βₖ. αᵢⱼₖ is the kernel integral, the expected number of i-events one j-event triggers through decay k. The branching matrix is Σₖ α, and a spectral radius below 1 means the model is stable.
- **Causality and ties:** an event excites only strictly later events. Same-stream events in one exchange group merge into one event with summed size; different streams in one group stay separate but cannot excite each other.
- **History:** resets at each valid-interval start, and the compensator integrates over valid time only.
- **Fitting:** with the decays fixed, the log-likelihood is concave and separates by target dimension. It is solved with EM warm-up and L-BFGS-B under μ, α ≥ 0, then a projected-Newton polish. The compensator is exact. The event term uses a stratified sample of up to 500,000 events per dimension (equal per training day, weighted by inverse sampling probability), which keeps it unbiased.
- **Decay selection:** five predeclared candidate sets (3 fast, 3 mid, 3 slow, 5 scales, 9 scales from 0.3 ms to 3 s) are each fitted on training days and scored with the exact validation likelihood. The best is selected; 9 scales won for all three symbols.
- **Diagnostics:** time-rescaling residuals should be i.i.d. Exp(1); the notebooks report KS statistics, variance and lag-1 autocorrelation. A six-stream all-level model is also fitted with the selected decays, for diagnostics only.

## 5. From arrival models to forecasts: the shared queue simulator

`src/saf/simulation/next_move.py`. Each arrival model is turned into P(next move up) by simulating the two best queues forward from the observed book. Every model uses the same rules, so forecasts differ only through the arrival intensities.

**Fitted on training days** (in addition to the arrival models):

- **Best-quote rates** for the simulator: the Poisson time-of-day rates and the queue-reactive × time-of-day rates of section 4.
- **Size draws** (`fit_size_sampler`, from 5 evenly spaced training days), by stream and own-queue bucket:
  - joins: the shares added;
  - executions and cancels: the fraction of the own queue removed (a fraction ≥ 1 empties the queue).

  Poisson and queue-reactive rates count raw rows, so they use raw-row draws. Hawkes counts tie-merged events, so it uses merged draws.

**Start state at a forecast point t** (nothing after t is read):

- best-bid size, best-ask size and spread from the quote at t;
- the time-of-day bin of t;
- for Hawkes only, the excitation left by that day's events strictly before t, with history reset at each valid interval.

**One path:**

1. Draw the next event time and stream from the model's intensities:
   - Poisson and queue-reactive: exact competing exponentials. Queue-reactive rates are re-read after every event as the queues change.
   - Hawkes: Ogata thinning, with the excitation decaying between events and jumping at each simulated event.
   - Improvements get zero intensity at a 1-tick spread, where they are impossible.
2. Apply the event:
   - **Join:** the own queue grows by a size draw.
   - **Execution or cancel:** the own queue shrinks by a drawn fraction. If the fraction is ≥ 1 the queue empties: bid empty → mid down, ask empty → mid up.
   - **Improve:** a new best inside the spread: bid improvement → mid up, ask improvement → mid down.
3. Stop at the first mid-price change, which is the label being forecast, so no price-reset rule is needed. Paths still open after 10 s are counted as half up.

**Forecast.** With N = 1,000 paths per point and model, p = (n_up + 0.5·n_open + 0.5) / (N + 1), which is never 0 or 1. Each chunk of points draws from its own child of one seed sequence, so results do not depend on the number of workers. Monte Carlo noise adds about 1/(2N) ≈ 0.0005 nats to a log loss.

## 6. Forecast evaluation

On the 20,000 common validation points per symbol, six forecasts are scored against the observed next move y: base rate, imbalance benchmark, imbalance + context + flow, and the simulated Poisson, queue-reactive and Hawkes forecasts.

- **Scores:** log loss, Brier score, AUC, mean forecast and up-rate.
- **Paired gains:** the per-point log-loss difference against the imbalance benchmark (positive means the model beats it).
  - Uncertainty comes from 2,000 bootstrap draws resampling whole validation days (coarse with 5 days), plus a 15-minute block bootstrap for comparison.
  - `days_positive` counts the days a model wins.
- **Calibration:** observed up-frequency within deciles of each forecast, and forecast vs. queue imbalance.
- **Breakdowns:** log loss by validation day and by spread regime (1 / 2 / 3+ ticks).
- **Outputs:** in `artifacts/<symbol>_30d/`, the files `forecasts_validation.parquet` (one row per point and model) and `tables/forecast_*.csv`.

A simulated path is never matched against the actual path. Each model gives one probability per point, and that probability is scored against the realized direction.

## 7. Cross-asset layer

- **Per-symbol notebooks:** `notebooks/01_spy_30d_analysis.ipynb`, `02_nvda_30d_analysis.ipynb` and `03_ko_30d_analysis.ipynb` run sections 1–6 identically, changing only the symbol. Every setting is shared, so a change must be made in all three.
- **Comparison notebook:** `notebooks/04_cross_asset_comparison.ipynb` reads the per-symbol tables. It compares tick-size regimes, the logistic benchmark, arrival-model gains (per second and per event), and forecast gains against relative tick size and by spread regime.
- **Joint Hawkes** (section 6 of the comparison notebook): one model over all 24 best-quote streams of the three instruments.
  - Fitted on the same training days with the "3 fast" decays and 200,000 sampled events per dimension.
  - Compared on validation likelihood with each instrument's own model, fitted the same way.
  - Sessions merge the instruments for a date and intersect their valid intervals.
  - The joint model's gain over the own models measures cross-instrument excitation; the branching-matrix blocks show its direction and timescale.

## 8. Final test run (pending)

1. **Freeze** every choice:
   - model specifications and the selected Hawkes decay set per symbol;
   - queue-reactive buckets and fallback;
   - simulator rules, path count and size draws;
   - forecast-point sampling and evaluation settings.
2. **Do not refit.** Training-day fits are reused as they are; nothing is reselected on the test days.
3. **Score once:** build the eligible test points and sample 4,000 per test day. Simulate with the frozen models; Hawkes start states use test-day history before each point, as on validation. Score the six forecasts exactly as in section 6.
4. **Report** the test-day results alongside the validation results, for all three symbols.

## Code map

| Step | Code |
|---|---|
| Replay and processing | `scripts/process_days.py`; `saf.data.ingest`, `book`, `events`, `replay`, `queue_state`, `event_log`, `day_grid` |
| Labels and features | `saf.data.day_grid` (grid labels); `design()` and `model_matrix()` in the notebooks |
| Logistic benchmark | scikit-learn in the notebooks (section 3); `saf.models.imbalance` for the standalone helper |
| Poisson | `saf.models.poisson`; time-of-day rates in the notebooks (section 4) |
| Queue-reactive | `saf.models.queue_reactive` (`quantile_groups`, `coarsen`, `fit_rates`, `evaluate`) |
| Hawkes | `saf.models.hawkes` (`load_session`, `collect`, `fit`, `evaluate`, `residual_table`) |
| Simulator | `saf.simulation.next_move` (`best_quote_rates`, `fit_size_sampler`, `hawkes_excitation`, `forecast`) |
| Evaluation | notebooks, sections 7–8 |
| Cross-asset comparison and joint Hawkes | `notebooks/04_cross_asset_comparison.ipynb` |
