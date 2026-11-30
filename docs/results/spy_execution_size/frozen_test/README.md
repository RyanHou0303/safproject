# Frozen test results for the SPY execution-size extension

The two parameter sets and 40-share cutoffs from the 20-day training fit were fixed before scoring these five final dates. The size-marked model improved the combined new-order score on every test day. Across 13,214,544 new orders, the gain was 7,145.90 nats, or **0.541 nats per 1,000 additions**, compared with 0.539 on validation.

| Test date | New orders | Bid-side gain (nats) | Ask-side gain (nats) | Gain per 1,000 new orders (nats) |
|---|---:|---:|---:|---:|
| Nov 20 | 4,283,915 | +1,116.00 | +942.86 | +0.481 |
| Nov 23 | 2,377,151 | −197.99 | +1,313.66 | +0.469 |
| Nov 24 | 2,503,933 | +642.94 | +653.01 | +0.518 |
| Nov 25 | 2,935,639 | +1,311.94 | +1,100.69 | +0.822 |
| Nov 27 | 1,113,906 | −14.97 | +277.76 | +0.236 |

The regular scoring window was 09:45–15:45 New York time. The November 27 early close used 09:45–13:00 and the corresponding first 13 background-rate bins. Split-level gains per 1,000 use the pooled event counts.

| New-order target | Validation gain (nats) | Test gain (nats) | Positive test days |
|---|---:|---:|---:|
| Join the best bid | +3,120.70 | +3,833.89 | 5/5 |
| Join the best ask | +2,827.11 | +3,269.77 | 5/5 |
| Improve the best bid | +310.60 | −975.97 | 0/5 |
| Improve the best ask | +1,267.31 | +1,018.21 | 5/5 |

The result supports a modest improvement in predicting aggregate new-order arrivals for this venue and period. The bid-improvement losses limit claims about individual event types.

Hubert's reference scoring functions and the independent time-ordered evaluator agreed within 0.000018 nat on every combination of day, model and target. Results apply to Nasdaq SPY, these five held-out dates and this scoring rule. [Method and validation results](../README.md) · [Daily test scores](daily_additions.csv) · [Test scores by target and date](addition_types_by_day.csv)
