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
   ├─ 3. features                                 book state, recent order flow, time of day, Hawkes excitation
   │
   ├─ 4. benchmark: logistic regression           fit on training days → P(up) directly
   │
   ├─ 5. arrival models (fit on training days)
   │      Poisson time of day · queue-reactive × time of day · multivariate Hawkes
   │      scored on validation days by exact held-out likelihood          → Result 1
   │
   ├─ 6. shared queue simulator: each arrival model → P(up) by Monte Carlo
   │
   ├─ 7. loss functions and forecast evaluation on common validation points → Result 2
   │      log loss (primary), Brier, AUC, calibration, paired gains vs. the benchmark
   │
   └─ 8. statistical inference: bootstrap intervals, HAC and day-level tests, Holm adjustment

 9.  cross-asset layer: same pipeline per symbol, comparison notebook, joint Hawkes model
 10. final run: frozen choices scored once on the test days (05_test_results.ipynb)
```

The parts that go beyond a standard queue-imbalance study are summarized in [What goes beyond the standard setup](#what-goes-beyond-the-standard-setup) at the end.

## Data split and what each step may use

The same 30 sessions (2026-10-16 to 2026-11-27, 09:45–15:45 New York time; 11-27 closes at 13:00) are used for every symbol, split chronologically in `configs/spy_30d.csv`:

| Split | Days | Used for |
|---|---|---|
| Training | 20 (10-16 to 11-12) | Every fitted quantity: rates, queue-size buckets, Hawkes parameters, logistic coefficients, feature scaling, simulator size draws |
| Validation | 5 (11-13 to 11-19) | (a) choices: Hawkes decay set, bucket-count sensitivity; (b) all scores reported so far: arrival-model likelihoods and next-move forecasts |
| Test | 5 (11-20 to 11-27) | Nothing yet. Scored once after every choice is frozen (section 10) |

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

**Eligible points** (`design()` in the notebooks): a valid quote, not censored, and at least 10 seconds into the window, so recent-flow features exist. This gives about 108,000 eligible validation points per symbol. The logistic models are scored on all of them. The forecast comparison (section 7) uses a random sample of 4,000 per validation day (20,000 per symbol, seed 7), the same points for every model.

## 3. Features

Every feature at grid second t uses only information strictly before t: the quote of the last complete exchange group before t, and event counts in windows [t − w, t). Feature scaling (mean and standard deviation) is estimated on training days only.

**Why these features.** At a 1-tick spread the mid price can only move when one best queue empties (or, at wider spreads, when an order improves inside the spread). The direction of the next move is then a race between the two queues: which empties first, or which side improves first. Every feature below is a proxy for one input to that race: how long each queue is, how fast orders are arriving and leaving on each side, and how the speed of arrival varies through the day.

### 3a. Book-state features (the race's starting position)

| Feature | Definition | Why it should help |
|---|---|---|
| Queue imbalance I | (q_b − q_a)/(q_b + q_a), with q_b, q_a the best-bid and best-ask sizes | The smaller queue is more likely to empty first, so the mid tends to move toward it: I > 0 (deep bid, thin ask) predicts an up move. Scale-free and bounded in [−1, 1], so comparable across symbols and times. This is the benchmark's only feature. |
| Spread group | Dummies for 2 and 3+ ticks (1 tick is the reference) | The move mechanism changes with the spread: at 1 tick only depletion moves the mid; at 2+ ticks improvements inside the spread also can, and they come from either side. |
| Imbalance × wide spread | I · 1{spread ≥ 2} | Lets the imbalance slope differ when improvements are possible, since queue sizes matter less when the race can be decided by a new price level. |
| Log depth | log(1 + q_b + q_a) | Deeper books take longer to deplete and imbalance means less per share. Logged because queue sizes are heavy-tailed. |
| Time of day | 23 dummies for the 15-minute bins (first bin is the reference) | Activity and the share of up moves vary through the day (busier open and close). |

### 3b. Order-flow features (how fast the race is running)

From `seconds.npz` (`top_counts`): per-second counts of additions, executions and cancellations at the best, per side (6 streams).

| Feature | Definition | Why it should help |
|---|---|---|
| Recent counts | log(1 + count) per stream over the past 1 s and the past 10 s (12 features) | Order arrivals cluster: a burst of cancels or trades on one side predicts more of the same in the next seconds, which speeds up that queue's depletion. Two windows capture short and slower clustering. Logged because counts are overdispersed. |
| Order-flow imbalance (OFI) | sign(x)·log(1 + \|x\|), with x = (bid adds − bid executions − bid cancels) − (same for the ask), over 1 s and 10 s (2 features) | Net flow into the bid minus net flow into the ask; the order-flow-imbalance literature finds it explains short-horizon price changes. The signed log keeps the sign and compresses large bursts. |

The full logistic model therefore has 42 features: 1 (imbalance) + 27 (context) + 14 (flow).

### 3c. Microstructure features (added after the validation review)

Three further groups (`saf.micro_features`), each tested as an addition to the context + flow model and all together as `micro`. Sources were checked before implementation (see the notes on what could and could not be verified).

| Group | Features | Definition | Source and motivation |
|---|---|---|---|
| **F1** imbalance shape by spread | Imbalance-bin × spread-group dummies (replace the linear imbalance and imbalance × wide-spread terms) | 10 equal bins on [−1, 1] plus a separate bin for exactly 0, crossed with 1 / 2 / 3+ ticks; cells with under 500 training rows merge with the nearest populated bin in the same spread group; the most populated cell is the reference | Gould and Bonart (2016) find local (non-parametric) logistic fits slightly outperform the logistic in imbalance; Stoikov's micro-price (2018) discretizes imbalance and spread (full text not accessible; secondary sources). Our validation curves are steeper beyond ±0.75 and jump at zero |
| **F2** depletion pressure | `dep1`, `dep10`, `net1`, `net10` | For each side, R = shares removed by executions and cancels at the best and J = shares added by joins and improvements over [t − w, t), w = 1, 10 s; q = best-queue size. `dep` = R/(q + R) bid minus ask; `net` = (J − R)/(q + R) bid minus ask | Cont and de Larrard (2013): with balanced flow the up-move probability depends only on the two queue sizes; with unbalanced flow, depletion times depend on the rates. Our diagnosis found clustered same-side cancels that a size-only state misses |
| **F4** last move and level age | `last_dir`, `last_dir × log(1 + time since)`, `last_dir × 1{1 tick}`, `log(1 + age_bid) − log(1 + age_ask)`, `fresh_bid`, `fresh_ask` | Sign of the last mid-price change at or before t and the seconds since it; age of the current best bid and ask prices; fresh = age under 1 s | Robert and Rosenbaum (2011): alternations vs. continuations of price changes for large-tick assets; Huang, Lehalle and Rosenbaum (2015): mean-reverting reference-price moves; Cont and de Larrard (2013): new queue sizes after a move. Share of 1-second mid changes that reverse the previous one on training days: KO 0.56, NVDA 0.51, SPY 0.50 |

F4 needs event-time quote changes, which the original processing did not keep: `scripts/quote_changes.py` replays each day once more and writes `quote_changes.npz` (every best bid/ask price change), and fails a day unless the next-move labels rebuilt from it equal `grid.npz` exactly.


### 3d. Features inside the arrival models

The arrival models use the same kinds of information, but as intensities of each stream rather than as regression inputs:

- **Poisson time of day:** the 15-minute bin.
- **Queue-reactive:** the state (spread group, best-bid size bucket, best-ask size bucket), with 8 size buckets per side chosen to have roughly equal training exposure.
- **Hawkes:** the exponentially decayed counts of each stream's past events, S_jk(t) = Σ over j-events s < t of exp(−β_k (t − s)), for 8 streams × 9 decays (0.3 ms to 3 s). These are the continuous-time version of the recent-count features: instead of two fixed windows, a fitted combination of nine timescales.

The simulator turns these into a forecast, so the arrival-based forecasts use the queue sizes and spread at t (as the starting state), the time of day and, for Hawkes, the whole recent event history.

## 4. Benchmark: logistic regression

Logistic regression for P(next move up) at each grid second, fitted on all eligible training points (scikit-learn, L2 with C = 1, features standardized with training mean and standard deviation; with about 430,000 training rows the penalty is negligible):

P(y_t = 1 | x_t) = 1 / (1 + exp(−(θ₀ + θᵀx_t)))

| Model | Features (section 3) |
|---|---|
| `base_rate` | None: the training up-frequency |
| `imbalance` | Queue imbalance. **This is the benchmark.** |
| `imbalance_context` | + spread group, imbalance × wide spread, log depth, time-of-day bin |
| `imbalance_context_flow` | + recent order-flow counts and order-flow imbalance |
| `flow_f1`, `flow_f2`, `flow_f4`, `micro` | context + flow plus F1, F2, F4, or all three (section 3c) |

The logistic models produce probabilities directly; they do not use the simulator. They are fitted by minimizing log loss (section 7), the same loss they are evaluated on.

## 5. Arrival models

All three models describe the timing of the eight best-quote streams. They are fitted on training days only, then scored on validation days by exact held-out log-likelihood (Result 1).

### 5a. Poisson, time of day

- One rate per stream and 15-minute window: λ = count / valid exposure seconds, pooled over training days.
- Held-out score: the Poisson log-likelihood of each validation window's count given its exposure, compared with a constant rate per stream.

### 5b. Queue-reactive × time of day

- **State:** spread group (1, 2, 3+ ticks) × best-bid size bucket × best-ask size bucket.
- **Buckets:** 8 per side requested, built from a fine share grid so that each has roughly equal training exposure. Ties merge some edges, giving 7 per side for SPY (147 states in all).
- **Rate per state:** λ(state, stream) = count credited to the state just before each event / time the book spent in that state. Time with no events counts.
- **Sparse states:** a state with under 60 training seconds falls back to its spread group's pooled rate. None needed it in the final fits.
- **Time of day:** the forecast model multiplies each stream's state rate by a training time-of-day factor (time-of-day rate / overall rate).
- **Sensitivity:** 2, 4, 8, 12 and 16 buckets per side are compared on validation likelihood (a check, not a selection).

### 5c. Multivariate Hawkes

One dimension per stream (8 per instrument; dimensions are named `<SYMBOL>:<stream>`). For dimension i:

λᵢ(t) = μᵢ,b(t) + Σⱼ Σₖ αᵢⱼₖ · βₖ · Σ over j-events s < t of exp(−βₖ (t − s))

- **Baseline:** μ is piecewise constant over the 24 time-of-day bins, so α = 0 is exactly the Poisson time-of-day model and the two likelihoods are directly comparable.
- **Kernel:** a sum of exponentials with fixed decays βₖ. αᵢⱼₖ is the kernel integral, the expected number of i-events one j-event triggers through decay k. The branching matrix is Σₖ α, and a spectral radius below 1 means the model is stable.
- **Causality and ties:** an event excites only strictly later events. Same-stream events in one exchange group merge into one event with summed size; different streams in one group stay separate but cannot excite each other.
- **History:** resets at each valid-interval start, and the compensator integrates over valid time only.
- **Fitting:** with the decays fixed, the log-likelihood is concave and separates by target dimension. It is solved with EM warm-up and L-BFGS-B under μ, α ≥ 0, then a projected-Newton polish. The compensator is exact. The event term uses a stratified sample of up to 500,000 events per dimension (equal per training day, weighted by inverse sampling probability), which keeps it unbiased.
- **Decay selection:** five predeclared candidate sets (3 fast, 3 mid, 3 slow, 5 scales, 9 scales from 0.3 ms to 3 s) are each fitted on training days and scored with the exact validation likelihood. The best is selected; 9 scales won for all three symbols.
- **Diagnostics:** time-rescaling residuals should be i.i.d. Exp(1); the notebooks report KS statistics, variance and lag-1 autocorrelation. A six-stream all-level model is also fitted with the selected decays, for diagnostics only.

## 6. From arrival models to forecasts: the shared queue simulator

`src/saf/simulation/next_move.py`. Each arrival model is turned into P(next move up) by simulating the two best queues forward from the observed book. Every model uses the same rules, so forecasts differ only through the arrival intensities.

**Fitted on training days** (in addition to the arrival models):

- **Best-quote rates** for the simulator: the Poisson time-of-day rates and the queue-reactive × time-of-day rates of section 5.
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

## 7. Loss functions and forecast evaluation

### 7a. Loss functions

Three losses are used, one per job. Each is a proper scoring rule: its expected value is minimized by reporting the true distribution, so a model cannot improve its score by distorting its forecast.

**1. Point-process log-likelihood (arrival models: fitting, selection and Result 1).** For a model with intensities λ_i(t) observed over valid time [0, T],

log L = Σ_i ( Σ over i-events t_n of log λ_i(t_n) − ∫₀ᵀ λ_i(t) dt ).

- *Used for:* fitting the Hawkes parameters (maximum likelihood), choosing the decay set, and scoring all arrival models on held-out days. Poisson and queue-reactive rates are maximum-likelihood estimates of the same likelihood with piecewise-constant intensities.
- *Reported as:* the held-out gain over a constant rate per stream, in nats per second and nats per event.
- *Why it is meaningful:* it scores the whole timing of the order flow, which is exactly what the arrival models claim to describe. Differences are log-likelihood ratios: a gain of g nats per event means the model assigns each observed event e^g times the probability density the reference does. The models are nested (α = 0 gives the Poisson time-of-day model exactly; constant rates are a special case of both), so the comparisons are like-for-like. Caveat: Hawkes counts tie-merged events and the queue-reactive model counts raw rows, so per-event figures across those two families are approximate.

**2. Log loss (forecasts: primary score and logistic fitting).** For an observed next-move direction y ∈ {0, 1} and forecast p = P(up),

ℓ(p, y) = −[y log p + (1 − y) log(1 − p)],

averaged over points. The paired gain of a model over the benchmark at each point is Δ = ℓ(p_bench, y) − ℓ(p_model, y), positive when the model is better.

- *Why it is meaningful:* it is the negative log-likelihood of the observed directions, so it rewards both getting the direction right and stating the right confidence. A coin flip scores log 2 ≈ 0.693; the gain over the base rate is the information (in nats) a forecast adds. It penalizes confident mistakes heavily, which is exactly where the simulated forecasts fail (they are overconfident). It is also the loss the logistic benchmark is fitted on, so the benchmark is evaluated on its own objective, a demanding comparison for the simulators, which are not fitted to directions at all.
- *Why direction only:* the label is the sign of the next mid change, ignoring its timing and size. That is the quantity the queue race determines, it is defined at every point, and it needs no choice of horizon.

**3. Brier score (robustness check).** (p − y)², averaged. Also proper, but bounded, so a few extreme forecasts cannot dominate it. If log loss and Brier agree, a result is not driven by a handful of overconfident points.

**Diagnostics that are not losses:**

- **AUC:** the probability that a random up-move point gets a higher forecast than a random down-move point. It measures ranking only and ignores calibration, so it separates "ranks points well" from "states the right probabilities".
- **Calibration:** the observed up-frequency within deciles of each forecast. It shows *how* a model loses log loss (for the simulators, forecasts too far from 0.5).

### 7b. Evaluation design

On the 20,000 common validation points per symbol, six forecasts are scored against the observed next move y: base rate, imbalance benchmark, imbalance + context + flow, and the simulated Poisson, queue-reactive and Hawkes forecasts.

- **Scores:** log loss, Brier score, AUC, mean forecast and up-rate.
- **Paired gains:** the mean of Δ against the imbalance benchmark, with intervals and tests (section 8). `days_positive` counts the days a model wins.
- **Calibration and ranking:** calibration deciles, forecast vs. queue imbalance, ROC curves, and AUC by spread regime and day.
- **Breakdowns:** log loss by validation day and by spread regime (1 / 2 / 3+ ticks).
- **Outputs:** in `artifacts/<symbol>_30d/`, the files `forecasts_validation.parquet` (one row per point and model) and `tables/forecast_*.csv`.

A simulated path is never matched against the actual path. Each model gives one probability per point, and that probability is scored against the realized direction.

## 8. Statistical inference

With 5 validation (and 5 test) days, each claim needs an uncertainty statement that respects how little independent data there is. Code: `saf.evaluation.inference` (tested in `tests/test_inference.py`); used in sections 3, 6 and 8 of notebooks `01`–`03` and throughout `05_test_results.ipynb`.

**Hypotheses.**

- *Forecasts:* for each model m, H0: E[Δ_m] = 0, where Δ_m is the per-point log-loss gain over the imbalance benchmark (two-sided).
- *Logistic features:* the same test for imbalance vs. the base rate, and for the richer logistic models vs. imbalance alone.
- *Arrival models:* H0: the held-out log-likelihood gain per second of Hawkes (and queue-reactive × time of day) over Poisson time of day is zero.

**Why ordinary standard errors are wrong here.** Points one second apart share the same next move, and spread regimes and activity persist for minutes, so per-point gains are strongly positively correlated within a day. Treating 20,000 points as independent would overstate significance. Days are the only units that are plausibly independent, and there are 5 of them.

**Tests reported for every paired gain** (they make different dependence assumptions, so agreement is what matters):

| Test | What it assumes | Notes |
|---|---|---|
| Day bootstrap 95% interval | Days independent; any dependence within a day | 2,000 resamples of whole days. With 5 days it is coarse and tends to be too narrow (anti-conservative) |
| 15-minute block bootstrap 95% interval | Blocks roughly independent | About 120 blocks per split; finer, ignores dependence between adjacent blocks |
| HAC t-test (Diebold–Mariano type) | Dependence decays within about 30 minutes | Newey–West variance of the mean gain from 15-minute block sums, Bartlett weights, lag 2, autocovariances only within a day. Normal p-value |
| Day-level t-test | Days independent and roughly normal | t-test on the 5 daily mean gains (df = 4). The most conservative |
| Exact sign test | Days independent | On the number of days won. With 5 days the smallest two-sided p is 0.0625, so it can support but never establish a claim alone |

**Multiple comparisons.** Each symbol compares five forecasts with the benchmark; HAC p-values are Holm-adjusted within that family (`hac_p_holm`). On the test run the primary family is all 15 comparisons (3 symbols × 5), adjusted together.

**Decision rule.** A forecast is called significantly better or worse than the benchmark only if the Holm-adjusted HAC p-value is below 0.05 *and* the day-level t-test agrees in sign. If only the HAC test rejects, the result is reported as "significant within days, not across days".

**Monte Carlo noise.** With N = 1,000 paths, the simulated probabilities carry sampling noise that adds about 1/(2N) ≈ 0.0005 nats to their log loss, a small bias against the simulators; it is an order of magnitude below the gaps being tested.

**Model selection.** The validation days also chose the Hawkes decay set (one choice among five), so validation results are mildly optimistic for Hawkes. The test run is the confirmatory step: every setting is frozen before it (`notebooks/test_configs/`), and its tests are the ones that count.

**Validation-day results** (gain in nats per point, positive = better; p is the HAC p-value, Holm-adjusted within symbol for the forecast rows; day p is the day-level t-test; then days won):

| Comparison | SPY | NVDA | KO |
|---|---|---|---|
| Imbalance vs. base rate (all rows) | +0.0111, HAC p < 1e-6, day p = 0.0001, 5/5 | +0.0109, p < 1e-6, day p = 0.0005, 5/5 | +0.0223, p < 1e-6, day p = 0.0007, 5/5 |
| Context + flow vs. imbalance (all rows) | +0.0005, p = 0.008, day p = 0.12, 4/5 | +0.0010, p < 1e-6, day p = 0.006, 5/5 | +0.0025, p = 0.0002, day p = 0.08, 4/5 |
| Hawkes forecast vs. imbalance | −0.0024, Holm p = 0.007, day p = 0.07, 0/5 | +0.0009, Holm p = 0.35, day p = 0.40, 3/5 | −0.0040, Holm p = 0.014, day p = 0.09, 1/5 |
| Poisson forecast vs. imbalance | −0.0061, Holm p < 1e-6, day p = 0.012, 0/5 | −0.0064, p < 1e-6, day p = 0.013, 0/5 | −0.0131, p < 1e-6, day p = 0.015, 0/5 |
| Queue-reactive forecast vs. imbalance | −0.0450, Holm p < 1e-6, day p = 0.0003, 0/5 | −0.0152, p < 1e-6, day p = 0.004, 0/5 | −0.0234, p < 1e-6, day p = 0.007, 0/5 |
| Hawkes vs. Poisson time of day, arrivals (nats/s) | +455, day p = 0.002, 5/5 | +422, day p = 0.0001, 5/5 | +44, day p = 0.0007, 5/5 |

Reading: imbalance is informative on every test; Hawkes explains arrivals on every day for every symbol; the Poisson and queue-reactive simulators are significantly worse than the benchmark; the Hawkes forecast ties the benchmark for NVDA and loses for SPY and KO within days, but not significantly across days. Order-flow features add significantly to imbalance for NVDA on both the HAC and day-level tests, and for SPY and KO only within days.

## 9. Cross-asset layer

- **Per-symbol notebooks:** `notebooks/01_spy_30d_analysis.ipynb`, `02_nvda_30d_analysis.ipynb` and `03_ko_30d_analysis.ipynb` run sections 1–8 identically, changing only the symbol. Every setting is shared, so a change must be made in all three.
- **Comparison notebook:** `notebooks/04_cross_asset_comparison.ipynb` reads the per-symbol tables. It compares tick-size regimes, the logistic benchmark, arrival-model gains (per second and per event), and forecast gains against relative tick size and by spread regime.
- **Joint Hawkes** (section 6 of the comparison notebook): one model over all 24 best-quote streams of the three instruments.
  - Fitted on the same training days with the "3 fast" decays and 200,000 sampled events per dimension.
  - Compared on validation likelihood with each instrument's own model, fitted the same way.
  - Sessions merge the instruments for a date and intersect their valid intervals.
  - The joint model's gain over the own models measures cross-instrument excitation; the branching-matrix blocks show its direction and timescale.

## 10. Final test run (pending)

1. **Freeze** every choice:
   - model specifications and the selected Hawkes decay set per symbol;
   - queue-reactive buckets and fallback;
   - simulator rules, path count and size draws;
   - forecast-point sampling and evaluation settings.
2. **Do not refit.** Training-day fits are reused as they are; nothing is reselected on the test days.
3. **Score once:** build the eligible test points and sample 4,000 per test day. Simulate with the frozen models; Hawkes start states use test-day history before each point, as on validation. Score the six forecasts exactly as in section 7, with the tests of section 8.
4. **Report** the test-day results alongside the validation results, for all three symbols.

## Code map

| Step | Code |
|---|---|
| Replay and processing | `scripts/process_days.py`; `saf.data.ingest`, `book`, `events`, `replay`, `queue_state`, `event_log`, `day_grid` |
| Labels and features | `saf.data.day_grid` (grid labels); `design()` and `model_matrix()` in the notebooks (section 3) |
| Logistic benchmark | scikit-learn in the notebooks (section 3); `saf.models.imbalance` for the standalone helper |
| Poisson | `saf.models.poisson`; time-of-day rates in the notebooks (section 4) |
| Queue-reactive | `saf.models.queue_reactive` (`quantile_groups`, `coarsen`, `fit_rates`, `evaluate`) |
| Hawkes | `saf.models.hawkes` (`load_session`, `collect`, `fit`, `evaluate`, `residual_table`) |
| Simulator | `saf.simulation.next_move` (`best_quote_rates`, `fit_size_sampler`, `hawkes_excitation`, `forecast`) |
| Evaluation | notebooks, sections 7–8 |
| Statistical inference | `saf.evaluation.inference` (`compare_to_benchmark`, `paired_test`, `daily_gain_test`, `holm`) |
| Cross-asset comparison and joint Hawkes | `notebooks/04_cross_asset_comparison.ipynb` |

## What goes beyond the standard setup

The usual next-move study regresses direction on queue imbalance. This project keeps that as the benchmark and adds:

1. **Full order-book reconstruction from message data**, with an exact observation mask and cross-checks, giving event streams at the best quote rather than snapshot features (section 1).
2. **Three nested arrival models scored by exact held-out likelihood**, so "does clustering matter" becomes a likelihood-ratio question with a clean nested reference (α = 0 is the Poisson model) (section 5).
3. **A multi-scale multivariate Hawkes model** with a time-of-day baseline, nine fixed timescales from 0.3 ms to 3 s, a concave likelihood fitted per dimension, exact compensators, unbiased event sampling, and explicit handling of simultaneous events within an exchange message group (section 5c).
4. **A shared queue simulator** that turns any arrival model into a direction forecast with the same queue mechanics, so the arrival models can be compared on the benchmark's own task and loss (section 6).
5. **Paired, dependence-aware inference** on a 5-day sample: day and block bootstrap, HAC tests, day-level tests, multiple-comparison control and a frozen, one-time test run (sections 8 and 10).
6. **Three instruments across the tick-size range** with identical settings, and a joint Hawkes model for cross-asset excitation (section 9).
