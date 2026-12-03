# Three-asset results: SPY, NVDA, KO (training and validation days)

Validation-day comparison from `notebooks/04_cross_asset_comparison.ipynb`, which reads the tables written by the per-symbol notebooks `01`–`03`. Every symbol uses the same 30 sessions (2026-10-16 to 2026-11-27), the same 20/5/5 chronological split, and the same settings. Test days are not loaded. Back to the [README](../README.md); SPY detail and the calibration diagnosis are in [results_spy_30d.md](results_spy_30d.md).

## Sample and tick-size regime

| | SPY | NVDA | KO |
|---|---:|---:|---:|
| Mean price | $756 | $193 | $95 |
| Relative tick | 0.13 bp | 0.52 bp | 1.05 bp |
| Spread at 1 / 2 / 3+ ticks | 17% / 34% / 49% | 30% / 47% / 23% | 71% / 24% / 6% |
| Events per day (median) | 18.2M | 10.9M | 0.63M |
| Mid-price changes per day (median) | 736k | 367k | 30k |
| Events per mid-price change | 25 | 30 | 21 |

NVDA's price fell from about $221 to $150 over these days, so its relative tick drifts from about 0.46 to 0.66 bp within the sample.

## Placement distances

A power law is rejected for every symbol and side. SPY's behind-the-best additions concentrate in a fixed-offset cluster 37–43 ticks out (mode 38–41 ticks). NVDA and KO place most orders 1 tick behind the best: about 40% of positive-distance additions sit at 1 tick for both, with medians of 2 ticks (KO) and 5–15 ticks (NVDA).

## Logistic benchmark

| Log-loss gain | SPY | NVDA | KO |
|---|---:|---:|---:|
| Imbalance vs. base rate | 1.60% (5/5 days) | 1.57% (5/5) | 3.22% (5/5) |
| + context + order flow vs. imbalance | 0.07% (4/5) | 0.14% (5/5) | 0.37% (4/5) |
| AUC, imbalance | 0.588 | 0.585 | 0.621 |

Imbalance is about twice as informative for the large-tick stock.

## Arrival models

Held-out log-likelihood gain over a constant rate, eight best-quote streams, nats per validation second (per best-quote event in brackets):

| Model | SPY | NVDA | KO |
|---|---:|---:|---:|
| Poisson time of day | 16.7 | 12.4 | 1.2 |
| Queue-reactive | 22.9 | 13.5 | 3.4 |
| Queue-reactive × time of day | 39.3 (0.17) | 23.7 (0.13) | 4.4 (0.34) |
| Hawkes, 9 scales (selected for all three) | 471.9 (2.0) | 433.5 (2.3) | 45.5 (3.5) |
| Hawkes spectral radius | 0.97 | 0.96 | 0.86 |

The ranking is the same for all three symbols. Excitation explains more per event as the tick grows. Queue state matters most for KO. For NVDA, queue state and time of day matter about equally, and the queue-reactive gain keeps rising past 8 buckets per side. Trades excite opposite-side joins everywhere: about 1.3 joins per execution for SPY, 1.7–1.8 for NVDA, and 3.7–3.8 for KO.

## Next-move forecasts

20,000 validation points per symbol, the same points for every model of that symbol. Paired log-loss gain against the queue-imbalance benchmark (positive is better), with 95% intervals from resampling 15-minute blocks and the number of validation days on which the model wins. The primary test (Hawkes vs. the benchmark, HAC t-test, Holm across the three symbols) is in the last row:

| Forecast | SPY | NVDA | KO |
|---|---|---|---|
| Base rate | −0.0108 [−0.0133, −0.0085] 0/5 | −0.0101 [−0.0124, −0.0078] 0/5 | −0.0192 [−0.0225, −0.0159] 0/5 |
| Logistic + context + flow | +0.0002 [−0.0004, +0.0008] 3/5 | +0.0010 [+0.0005, +0.0015] 5/5 | +0.0024 [+0.0008, +0.0039] 3/5 |
| Simulated Poisson | −0.0061 [−0.0079, −0.0043] 0/5 | −0.0064 [−0.0086, −0.0044] 0/5 | −0.0131 [−0.0173, −0.0089] 0/5 |
| Simulated queue-reactive | −0.0450 [−0.0494, −0.0402] 0/5 | −0.0152 [−0.0182, −0.0122] 0/5 | −0.0234 [−0.0293, −0.0177] 0/5 |
| Simulated Hawkes | −0.0024 [−0.0038, −0.0007] 0/5 | +0.0009 [−0.0009, +0.0027] 3/5 | −0.0040 [−0.0070, −0.0010] 1/5 |
| **Primary test** (Hawkes, Holm p) | 0.010, worse | 0.35, no difference | 0.029, worse |

AUC of the benchmark and the simulated Hawkes forecast: SPY 0.587 and 0.585, NVDA 0.583 and 0.592, KO 0.613 and 0.612. The simulated forecasts rank points as well as the benchmark and lose through calibration: they are overconfident, queue-reactive most of all.

**Log loss by spread regime** (benchmark → simulated Hawkes; **bold** where Hawkes is lower):

| Spread | SPY | NVDA | KO |
|---|---|---|---|
| 1 tick | 0.684 → 0.688 | 0.685 → 0.690 | 0.686 → 0.694 |
| 2 ticks | 0.680 → 0.683 | 0.678 → **0.674** | 0.646 → **0.641** |
| 3+ ticks | 0.683 → 0.685 | 0.688 → **0.684** | 0.688 → 0.693 |

At a 1-tick spread every simulated model loses on every symbol. At 2 ticks Hawkes beats the benchmark for NVDA and KO, and so does Poisson (0.675 and 0.638). For NVDA and KO, the overall result therefore largely reflects how much time the symbol spends at 1 tick. SPY is the exception: Hawkes loses narrowly at every spread. There, next moves are mostly queue depletions, and the clustered same-side cancellations found in the SPY diagnosis are what the state-driven simulators miss.

## Joint Hawkes model (cross-asset excitation)

One Hawkes model over all 24 best-quote streams (3 instruments × 8), compared with each instrument's own model fitted with the same decays (the "3 fast" set), sampling (200k events per dimension) and days. Validation gain, nats per second:

| | SPY | NVDA | KO |
|---|---:|---:|---:|
| Own model vs. time of day | 454.6 | 420.9 | 44.1 |
| Joint vs. own model | +6.4 | +20.4 | +1.2 |
| As a share of the own model's gain | 1.4% | 4.8% | 2.6% |
| Per event | 0.03 | 0.12 | 0.09 |
| Branching mass from the other instruments | 4.6% | 5.8% | 0.6% |

- **Direction:** SPY leads NVDA. SPY events trigger about 0.10 NVDA events per NVDA stream, twice the reverse.
- **Links:** the strongest links are same-direction: SPY improvements → NVDA joins on the same side, and SPY cancels → NVDA cancels on the same side.
- **Timescale:** SPY↔NVDA excitation sits mostly at the 0.3 ms decay. KO's small influence is mostly at 0.3 s.
- **Interpretation:** sub-millisecond co-movement between two Nasdaq books most likely reflects a common reaction to outside information, such as index futures or market makers quoting both names, rather than causation.
- **Limits:** gains are summed over the 5 validation days, with no per-day interval.

## Answer so far

- **Clustering and arrivals:** modelling clustering explains order arrivals by a wide margin for every symbol.
- **Clustering and direction:** it does not yet beat queue imbalance at forecasting the direction of the next move. Hawkes ties the benchmark for NVDA and loses narrowly for SPY and KO.
- **Tick size:** the dependence runs through the spread state rather than the symbol. Arrival-based forecasts are competitive at 2+ ticks and lose at 1 tick, where next moves are mostly queue depletions.
- **Cross-asset excitation:** small but consistent (see below).
- **Not done yet:** the test-day run.
