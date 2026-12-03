# Presentation outline (10 minutes, 10 content slides)

The current results are enough for a 10-minute talk, and a null finding is acceptable. The talk has:

- a clear question;
- a full pipeline;
- three instruments that span the tick-size range;
- a well-characterized null with an explanation of why it happens.

This version spends about half the time on methods (slides 2–6), so the null rests on a design the audience understands. Budget is about 55 seconds per slide, with methods slides a little longer and result slides shorter. A title slide is not counted.

## Slide plan

| # | Slide | Time | Content | Material on hand |
|---|---|---|---|---|
| 1 | **Question** | 0:45 | Order arrivals cluster in time. Does modelling that clustering predict the direction of the next mid-price move better than queue imbalance, and does the answer depend on relative tick size? | README intro |
| 2 | **Data and book reconstruction** | 1:00 | Databento Nasdaq TotalView-ITCH MBO. Replay every message in file order to rebuild the full book, using only complete exchange groups (`F_LAST`) and a valid-quote mask. Classify events into 6 all-level streams (add, execute, cancel × side) and 8 best-quote streams (join, improve, execute, cancel × side). Every day passes cross-checks: exposure, event-log, queue-state and grid counts agree, with 100% valid-quote coverage | `scripts/process_days.py`; `docs/implementation.md` |
| 3 | **Instruments and design** | 0:50 | SPY, NVDA and KO span the tick-size range: relative tick 0.13 / 0.52 / 1.05 bp; time at a 1-tick spread 17% / 30% / 71%; 18.2M / 10.9M / 0.63M events a day. 30 sessions (2026-10-16 to 11-27), 09:45–15:45 New York time; chronological 20 train / 5 validation / 5 test split; same settings for every symbol. Caveat: Nasdaq-only book, not the NBBO | Regime table; `artifacts/cross_asset_30d/figures/regimes.png` |
| 4 | **Arrival models I: Poisson and queue-reactive** | 1:10 | **Poisson:** one rate per stream and 15-minute window, λ = count / valid exposure seconds. **Queue-reactive:** rate per state (spread 1 / 2 / 3+ ticks × best-bid size bucket × best-ask size bucket, 147 states), λ(state) = count / time spent in that state, with a sparse-state fallback, multiplied by a time-of-day factor. Both are scored by exact held-out Poisson log-likelihood | `artifacts/<symbol>_30d/figures/seasonality.png`, `qr_rate_curves.png` |
| 5 | **Arrival models II: multivariate Hawkes** | 1:10 | λᵢ(t) = μᵢ(time of day) + Σⱼ Σₖ αᵢⱼₖ βₖ Σ over j-events s before t of exp(−βₖ(t − s)): a sum of exponential kernels over 8 dimensions. α = 0 gives the Poisson model exactly. Strictly causal, with one event per exchange group and stream. Decays fixed per candidate set; the likelihood is then concave and fitted with EM plus L-BFGS-B. The decay set is chosen on validation likelihood (9 timescales won for all three symbols). Checked with time-rescaling residuals | `hawkes_branching.png`, `hawkes_residual_qq.png` |
| 6 | **From arrivals to forecasts** | 1:10 | **Shared simulator:** start from the observed book at a grid second (best sizes, spread, time of day, and for Hawkes the excitation left by past events). Joins add shares; executions and cancels remove a fraction of the queue drawn from training events in the same stream and queue bucket. Stop at the first mid change: a queue emptying or a price improvement. With N paths, p = (n_up + 0.5·n_open + 0.5)/(N + 1), N = 1,000. **Benchmark:** logistic regression on queue imbalance. **Evaluation:** 20,000 common validation points per symbol, paired log-loss difference against the benchmark with 15-minute block-bootstrap intervals, one primary HAC (Diebold–Mariano) test of Hawkes vs. the benchmark (Holm across symbols), calibration by deciles | `src/saf/simulation/next_move.py`; pipeline diagram (to make) |
| 7 | **Result 1: clustering explains arrivals** | 0:50 | Hawkes far ahead of every other arrival model on every symbol, and more per event as the tick grows: 2.0 / 2.3 / 3.5 nats per event. Trades excite opposite-side joins (about 1.3 / 1.8 / 3.7 per execution). Fits are near-critical for SPY and NVDA (spectral radius 0.97, 0.96) and subcritical for KO (0.86) | Arrival-model table (`docs/results_cross_asset_30d.md`) |
| 8 | **Result 2: the null** | 0:50 | No simulated forecast beats queue imbalance. Hawkes vs. benchmark (primary test, Holm across symbols): SPY −0.0024 [−0.0038, −0.0007], p = 0.010; NVDA +0.0009 [−0.0009, +0.0027], p = 0.35 (a tie); KO −0.0040 [−0.0070, −0.0010], p = 0.029. Queue-reactive is worst everywhere. Imbalance itself is twice as informative for KO (3.2% vs. 1.6%) | `artifacts/cross_asset_30d/figures/forecast_gain_vs_tick.png` |
| 9 | **Why: calibration and the 1-tick regime** | 1:20 | The simulated forecasts rank points as well as the benchmark (similar AUC) but are overconfident. Every simulator loses at a 1-tick spread on every symbol; at 2 ticks Hawkes and Poisson beat the benchmark for NVDA and KO (SPY loses narrowly everywhere). At 1 tick moves are queue depletions, and the simulators miss clustered same-side cancellations: after a cancel, another same-side cancel follows 1.5–1.6× more often than the state model predicts, so imbalance fades faster in reality (correlation 0.52 vs. 0.67–0.73 simulated) | `forecast_calibration.png`; spread table; cancel-clustering figure (to make) |
| 10 | **Takeaways, limitations, next steps** | 0:45 | Clustering matters for *when* orders arrive, not yet for *where* the price goes next. Limitations: Nasdaq-only, 5 days per split, NVDA's tick drifts within the sample. Next: a Hawkes baseline that depends on queue state, aimed at the 1-tick regime; whether SPY's lead helps NVDA forecasts | README next steps |
| | **Total** | **9:50** | | |

The questions are outside the 10 minutes. Slide 9 carries the argument, so if time runs short, cut from slides 2–4, not 9.

## Before presenting, in order of value

1. **Score the test days once.** All current numbers are validation days, which were also used for model selection. One frozen run on the 5 test days (November 20–27) per symbol shows the null holds out of sample. It takes about an hour of compute. Slides 7–9 would then report test-day numbers.
2. **Recalibration check (optional, cheap).** Fit a calibration curve to each simulated forecast and rescore it. If Hawkes then matches or beats the benchmark, that shows directly that the gap is calibration rather than a lack of signal (slide 9).
3. **Three visuals still to make:**
   - a pipeline diagram (raw messages → book → event streams → arrival models → simulator → P(up) → evaluation) for slides 2 and 6;
   - one figure of the cancel-clustering evidence for slide 9 (observed vs. model-predicted next-event shares after a cancel);
   - one simulator schematic for slide 6 (queues, the four event types, the stopping rule), unless the pipeline diagram covers it.

## Leave out of the 10 minutes

- **Placement-distance tails:** a separate thread with its own null (no power law). Backup slide.
- **Joint Hawkes fit (cross-asset excitation):** small effect (1.4–4.8% of each own model's gain, SPY leads NVDA at 0.3 ms). One sentence on slide 7 or a backup slide.
- **Queue-reactive bucket sensitivity and the all-level Hawkes model:** backup slides.

## Backup slides

- Placement-distance tails by symbol (SPY cluster 37–43 ticks out; NVDA and KO mostly 1 tick behind the best).
- Queue-reactive rate curves by spread, and gain against the number of buckets.
- Hawkes decay-set comparison (validation likelihood per candidate) and time-rescaling KS before and after.
- The full forecast table with block-bootstrap intervals and days won, per symbol.
- Log loss by spread regime for all six forecasts.
