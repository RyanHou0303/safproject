# Order Flow and Price Prediction on Nasdaq — Draft Progress Report

*Checkpoint, November 30, 2026. SPY only so far; all numbers are training/validation results unless stated.*

## 1. Goal and setup

- **Question:** do order-flow models (Poisson, queue-reactive, Hawkes) forecast the direction of the next mid-price move better than a queue-imbalance logistic benchmark?
- **Data:** Databento Nasdaq `XNAS.ITCH` market-by-order (MBO) data for SPY, 30 sessions (2026-10-16 to 11-27; 11-27 is a half day), 09:45–15:45 New York time.
- **Split (provisional):** chronological, 20 training days, 5 validation days (11-13 to 11-19) and 5 test days (11-20 to 11-27).
- **Pipeline:**
  - full order-book replay from raw messages;
  - six event streams: bid/ask × add/execute/cancel;
  - eight best-quote streams for queue models: join, improve, execute and cancel, per side;
  - a 1-second quote grid with next-mid-move labels and censoring;
  - an event-level Parquet log for Hawkes.
- **Data quality:** 100% valid-quote coverage on all 30 days. All cross-checks pass: exposure, counts and valid intervals agree across the three accumulators. An independent order-ID ledger re-derived all 2.76M ordinary additions on 10-27 and found zero reference mismatches.
- **Reproducibility:** one command rebuilds every per-day input (about 3–4 h), and the analysis notebook runs end to end in about 80 min. Rebuilding 10-27 reproduced the existing files exactly. The test suite has 111 synthetic-case tests, all passing.

## 2. What we tried and found

### 2.1 Arrival rates: Poisson baseline

- **Rates:** additions and cancellations run at about 88 events/s per side, executions at about 1 event/s per side (10-27).
- **Overdispersion:** the within-15-minute-bin Fano factor is about 60 for additions and cancellations and about 6.5 for executions, so arrivals are far from Poisson even after seasonality.
- **Day-to-day variation:** activity varies about 8× across days, more than intraday seasonality. The validation days are busier than most training days.
- **Value of a time-of-day profile:** it adds only 16.6 nats/s on validation over a constant rate per stream.

### 2.2 Queue-reactive intensities

- **Model:** rates conditioned on spread (1, 2 or 3+ ticks) × best-bid size × best-ask size, using equal-exposure size buckets and time spent in each state as the denominator.
- **Validation gain over a constant rate:** 22.9 nats/s with 147 states, and 39.3 nats/s combined with time of day. The two effects are roughly additive.
- **State dependence comes mostly through the spread:** at 1 tick, executions are several times more frequent and cancellations rise about threefold with own-queue size. Joins depend on both queue sizes. Cancellations depend more on time of day than on queue state.
- **Bucket count:** the gain flattens beyond about 8 buckets per side.

### 2.3 Hawkes model (main empirical result)

- **Implementation:**
  - multivariate, with exponential kernels at fixed decay sets and a time-of-day baseline;
  - dimensions are instrument × stream, so the same code handles several instruments;
  - exact likelihood with a strictly causal intensity;
  - fitted by EM warm-up, then L-BFGS-B, then a projected-Newton polish;
  - convergence is checked by KKT conditions (all ≤ 6e-7).
- **Tie policy:** events of one stream in one exchange message group are merged into one event with summed size.

| Model (8 best-quote streams) | Validation gain vs constant rate (nats/s) |
|---|---:|
| Poisson, time of day | 16.6 |
| Queue-reactive | 22.9 |
| Queue-reactive × time of day | 39.3 |
| **Hawkes, 9 timescales (0.3 ms–3 s)** | **471.9** |
| Hawkes, 3 fast timescales (half the parameters) | 471.2 |

- **Gain size:** the Hawkes gain is about 12× the best non-Hawkes model's, and it wins on every validation day and stream. The comparison is approximate because Hawkes counts events after tie merging; this matters most for executions.
- **Timescale:** almost all the gain sits at the 0.3 ms decay.
- **Cross-side excitation:** an aggressive buy triggers about 1.3 bid joins, 0.6 bid improvements and 0.6 bid cancels.
- **Near-critical:** the branching matrix's spectral radius is 0.97, and about 96% of events are attributed to excitation.
- **Goodness of fit:** time-rescaling KS statistics drop from 0.28–0.44 (Poisson) to 0.04–0.09. Execution residuals remain overdispersed (variance 1.7–2.0), so the fit is not yet adequate for executions.
- **All-level model:** the six-stream all-level fit (314M training events) behaves the same way: spectral radius 0.98, and KS drops from 0.36–0.59 to 0.06–0.17.
- **Execution-size extension (teammate):**
  - small (≤40 shares) and large (>40 shares) executions excite later arrivals differently;
  - this gains about 0.54 nats per 1,000 new orders at or inside the best quote, on all 5 validation days;
  - it helps joins and hurts bid improvements.
  - *Caveat:* this analysis also scored the 5 test days, which our protocol keeps unloaded until models are frozen (see §4).

### 2.4 Next-mid-move benchmark (logistic)

- **Sample:** 107,950 labelled validation grid points; the up-move rate is 49.8%.

| Predictor set | Log loss | Brier | AUC |
|---|---:|---:|---:|
| Base rate | 0.6932 | 0.2500 | — |
| Queue imbalance | 0.6821 | 0.2445 | 0.588 |
| + spread context + recent order flow | 0.6816 | 0.2443 | 0.589 |

- **Imbalance:** a 1.6% improvement in log loss, consistent on 5/5 days. Context and order flow add only 0.07%.
- **Shape:** the probability of an up-move rises from 0.35 to 0.65 across the imbalance range. The response is steeper at the extremes than a linear logistic term allows.

### 2.5 Placement distances (Stage 1)

- **Clusters:** ordinary additions concentrate at the best quote and at $0.38–$0.43 behind it. On 10-27, exactly-40-share orders make up 97–99% of the $0.35–$0.45 band, present in all 360 minutes, which looks algorithmic. About 59% of behind-the-best additions over 30 days sit at 32–46 ticks, with further clusters near 180, 550, 2,000 and 5,500 ticks.
- **Weighting by shares:** this brings out a $2 band of 2,000–4,000-share orders.
- **Replacements:** they cluster at $7, $19, $23 and $30.
- **Tail fits:** power-law, exponential and lognormal fits are all rejected by KS. The fitted tails cover under 0.1% of additions (30-day fit) or sit right on a cluster (one-day fit, xmin $0.38, α ≈ 12). The evidence does not support power-law tails; placement looks like point masses on a smooth background.

## 3. Interpretation so far

- **Order flow is dominated by sub-millisecond self- and cross-excitation**, not by seasonality or queue state. A Hawkes model is necessary, not optional, for realistic simulation.
- **Queue state and excitation capture different structure:** a Hawkes baseline that depends on queue state is the natural combination.
- **The direction of the next move is only weakly predictable from the current book** (AUC about 0.59). The open question is whether simulated order flow adds information beyond imbalance.

## 4. Plan for the remaining time

**Decisions needed (team):**

- **Split:** freeze the 20/5/5 split and the rule for test-day use. The execution-size study already scored test days; those numbers should be re-run or reported as exploratory.
- **Hawkes decay set for simulation:** "3 fast" is recommended. Also decide whether to impose a stability constraint, since the fits are near-critical.
- **Queue-reactive buckets and streams:** 8 buckets per side is recommended. Also decide whether replacement legs and sweep fills belong in the best-quote streams.
- **Placement clusters:** treat them as point masses, exclude them, or restrict the tail study to 1–30 ticks.

**Work, in priority order:**

1. **Shared queue simulator:** drive the best queues with Poisson × time of day, queue-reactive × time of day, and Hawkes (Ogata thinning is already implemented), with common size, placement and price-reset rules.
2. **Forecast evaluation (the main question):** from each validation grid point, simulate to the next mid move. Score the upward probability against the logistic benchmark by log loss, Brier score and calibration, with day-block bootstrap intervals.
3. **Model refinements the diagnostics point to:**
   - a Hawkes baseline that depends on queue state;
   - a day-level intensity scale;
   - size marks or sweep handling for executions;
   - a nonlinear imbalance term for the benchmark.
4. **More instruments:** QQQ plus stocks with different relative tick sizes; the joint multi-instrument Hawkes fit is ready.
5. **Final run:** freeze configurations, run once on the test days, and write the final report.
