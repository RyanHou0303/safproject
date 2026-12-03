# SPY 30-day results (training and validation days)

Held-out comparisons from `notebooks/01_spy_30d_analysis.ipynb`. The [README](../README.md) carries the headline numbers; this page has the full tables and findings. The last section diagnoses why the simulated forecasts are miscalibrated.

## Sample and reproduction

**Sample.** Nasdaq `XNAS.ITCH` SPY MBO, 30 sessions from 2026-10-16 to 2026-11-27 (11-27 is a half day), 09:45–15:45 New York time. `configs/spy_30d.csv` splits them chronologically into 20 training days (10-16 to 11-12), 5 validation days (11-13 to 11-19) and 5 test days (11-20 to 11-27). The split was confirmed on 2026-11-30; test days are never loaded. Every day has 100% valid-quote coverage under the stated mask, and all per-day cross-checks pass.

**Reproduce.**

```bash
.venv/bin/python scripts/process_days.py --symbol SPY --all --jobs 6     # ~3-4 h; writes every per-day input to data/processed/spy_30d/SPY_<date>/
# then run notebooks/01_spy_30d_analysis.ipynb top to bottom (~80 min, ~7 GB peak; the all-level Hawkes cell is ~70 min)
```

Tables and figures go to `artifacts/spy_30d/{tables,figures}`; fitted Hawkes models go to `artifacts/spy_30d/hawkes_*.json`. `process_days.py` writes every file the notebook reads (`summary.json`, `time_bins.json`, `seconds.npz`, `grid.npz`, `placement.npz`, `queue_reactive.npz`, `events.parquet`, `events_meta.json`). Regenerating a day reproduces the existing files exactly (checked on 10-27).

**Held-out arrival-model comparison** (eight best-quote streams; validation log-likelihood gain per validation second over a constant rate per stream):

| Model | Gain (nats/s) | Notes |
|---|---:|---|
| Poisson, time-of-day rate | 16.6 | 15-minute bins |
| Queue-reactive (147 states) | 22.9 | spread × best-bid × best-ask size; flattens beyond 8 buckets per side |
| Queue-reactive × time of day | 39.3 | effects roughly additive |
| Hawkes, 9 timescales (selected) | 471.9 | 3 fast timescales: 471.2 with half the parameters |

Hawkes counts events after the tie policy (25.26M validation events) and queue-reactive counts raw rows (25.64M), so the comparison is approximate, most of all for executions. Hawkes beats time of day on every validation day and stream.

## Held-out next-move forecasts

Each arrival model drives one shared simulator of the best queues from the observed book at a validation grid point until the first mid-price change, giving P(next move up). Paths use the model's intensities (Hawkes paths start from the observed excitation) and shared rules: joins add shares, executions and cancellations remove a fraction of the own queue drawn from training events in the same stream and queue bucket, and emptying a queue or improving the quote ends the path. Scored on 20,000 validation points (4,000 per day, 1,000 paths each), the same points for every model:

| Forecast | Log loss | AUC | Gain vs. imbalance (nats) | 95% interval, 15-min blocks | Days better |
|---|---:|---:|---:|:---:|:---:|
| Base rate | 0.6931 | — | −0.0108 | [−0.0133, −0.0085] | 0/5 |
| Logistic: imbalance (benchmark) | 0.6823 | 0.587 | — | — | — |
| Logistic: + context + flow | 0.6821 | 0.587 | 0.0002 | [−0.0004, 0.0008] | 3/5 |
| Simulated: Poisson time of day | 0.6885 | 0.584 | −0.0061 | [−0.0079, −0.0043] | 0/5 |
| Simulated: queue-reactive × time of day | 0.7273 | 0.585 | −0.0450 | [−0.0494, −0.0402] | 0/5 |
| Simulated: Hawkes | 0.6847 | 0.585 | −0.0024 | [−0.0038, −0.0007] | 0/5 |

No simulated forecast beats the imbalance benchmark; Hawkes comes closest (0.35% worse log loss; primary test HAC p = 0.003, 0.010 after Holm across the three symbols), and Hawkes and Poisson still beat the base rate. All models rank points about equally well, so the gap is calibration: queue-reactive forecasts respond far too strongly to imbalance (0.19 and 0.82 at the extremes, against observed frequencies of about 0.34 and 0.66), and all three simulators lean slightly upward (mean forecast 0.513–0.523 against an up-rate of 0.500). Monte Carlo noise adds about 0.0005 nats. Forecasts are saved to `artifacts/spy_30d/forecasts_validation.parquet`; see notebook sections 7–8.

## Findings

- **Excitation dominates.** Almost all the Hawkes gain sits at the 0.3 ms timescale. The strongest links are trades exciting the opposite side of the book: an aggressive buy triggers about 1.3 bid joins, 0.6 bid improvements and 0.6 bid cancels. The branching matrix's spectral radius is 0.97 (near-critical), and about 96% of events are attributed to excitation. Time-rescaling KS statistics fall from 0.28–0.44 (Poisson) to 0.04–0.09. Executions remain overdispersed (residual variance 1.7–2.0). The six-stream all-level model behaves the same way: spectral radius 0.98, and KS falls from 0.36–0.59 to 0.06–0.17.
- **Queue state matters most through the spread.** At 1 tick, executions are several times more frequent and cancellations rise about threefold with own-queue size. Joins depend on both queue sizes. Cancellations depend more on time of day than on queue state.
- **Next mid move is weakly predictable.** Queue imbalance improves validation log loss by 1.6% over the base rate (5/5 days). Spread context and recent order flow add 0.07%. The up-move probability rises from 0.35 to 0.65 across the imbalance range, steeper at the extremes than a linear logistic term allows.
- **Counts are strongly overdispersed.** The within-bin Fano factor is about 60 for additions and cancellations and about 6.5 for executions. Day-to-day activity varies about 8×, more than intraday seasonality, and the validation days are busier than most training days.
- **Placement distances are not power-law tailed.** About 59% of behind-the-best additions sit at 32–46 ticks, with further fixed-offset clusters near 180, 550, 2,000 and 5,500 ticks. KS tests reject the fitted tails (bid xmin 6,170, α 2.48; ask xmin 1,380, α 2.54), which in any case cover under 0.1% of additions.

**Execution size and new limit orders.** We extended the SPY Hawkes model by allowing small and large executions to affect subsequent arrivals differently. The median execution size over 20 training days was 40 shares on each side, so we used ≤40 versus >40 shares and froze both models before scoring. The extension improved the log likelihood for new orders at or inside the best quotes on all five validation days and all five test days, gaining 0.539 and 0.541 nats per 1,000 new orders, respectively. On every test day, scores improved for orders joining either best quote but fell for orders raising the best bid. [Method and daily results](https://github.com/RyanHou0303/safproject/tree/68e9e8af7a5f2f6b5e43ad66bcb6fa8ae39e0fc5/docs/results/spy_execution_size)

## Why the simulated forecasts are miscalibrated (diagnosis, 2026-12-01)

All simulated forecasts rank points about as well as the benchmark (AUC about 0.585), so the loss is calibration. The diagnosis re-ran the Poisson and queue-reactive simulators on 4,000 of the validation points with the ending mechanism recorded, and labelled what ended each observed interval from the event logs (97% classified).

- **How moves happen.** At a 1-tick spread, 97% of next moves are a queue emptying; at 3+ ticks (about 70% of points on Nasdaq-only SPY), 63% are a price improvement inside the spread. The simulators reproduce these shares.
- **The shared rules are right at the start state.** Per queue state, the model's odds of which queue empties first match the data (for example 0.06 vs 0.06 and 0.93 vs 0.94 at the extremes), and improvement rates match training exactly. Logged events explain 99.99% of queue changes, so no state change is missing.
- **The error builds up along the path.** Imbalance at the forecast time correlates 0.52 with the imbalance just before the real move, against 0.67–0.73 in simulation, even though real paths have fewer best-quote events (median 3 vs 4). At strong imbalance the larger queue empties first in 40% of real depletions vs 22% under queue-reactive, typically through about 4 same-side cancels in separate exchange groups over about 46 ms, with no joins: a quote being withdrawn.
- **Cause: clustered cancels.** After a cancel, the next event is another same-side cancel 1.5–1.6× more often than the queue-reactive rates predict, and an opposite-side cancel about half as often; joins cluster on their own side too (about 1.3×). Rates that depend only on the current book cannot produce these runs. Hawkes captures part of this and is the best-calibrated simulator.
- **Upward lean.** Bid queues are larger on average (mean imbalance +0.17 at 1 tick), but moves stay 50/50 (up-rate 0.447 at zero imbalance at 1 tick). The logistic intercept absorbs this offset; the simulators translate the typical bid-heavy book into a 2-point upward lean. Training up-rates are 50.0%, so this is not drift between periods.

Implication: the miscalibration is evidence for the project's hypothesis (clustering matters for forecasting), not a simulator bug. The natural fixes are a Hawkes model whose baseline depends on queue state, or order-level queues in which a withdrawal removes whole orders. Not yet explained: Hawkes paths last too long (130 ms vs 96 ms observed).
