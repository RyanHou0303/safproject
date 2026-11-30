# Does trade size help predict new SPY limit orders?

The execution-size extension improved the combined arrival score for new limit orders on each of the five validation days. Across 13,972,261 additions, it gained 7,525.72 nats, or **0.539 nats per 1,000 new orders**. Most of that gain came from orders joining the existing best bid or ask.

## Baseline and extension

The team established the Nasdaq SPY order-book replay, event classification and chronological 20/5/5 split. Hubert's baseline uses eight event types at the best quotes. On each side it distinguishes orders joining the best price, orders improving it, executions and cancellations. A past event changes the arrival rate of each type through nine exponential decay rates. A separate background rate for each 15-minute bin captures time-of-day variation. The team's notebook selected the nine-rate specification on the validation split. [Analysis notebook](https://github.com/RyanHou0303/safproject/blob/fb078059c4677fb9a15032094a60356de94eabe2/notebooks/01_spy_30d_analysis.ipynb) · [Hawkes implementation](https://github.com/RyanHou0303/safproject/blob/fb078059c4677fb9a15032094a60356de94eabe2/src/saf/models/hawkes.py) · [Date split](https://github.com/RyanHou0303/safproject/blob/fb078059c4677fb9a15032094a60356de94eabe2/configs/spy_30d.csv)

The team had already identified execution-size marks and sweep-aware treatment as possible extensions. Its event log already sums shares when executions within one exchange message group and stream are merged. Here we implement and evaluate one specific version of the size-mark proposal. [Team discussion of extensions](https://github.com/RyanHou0303/safproject/blob/fb078059c4677fb9a15032094a60356de94eabe2/README.md#L173-L181) · [Event merge and size field](https://github.com/RyanHou0303/safproject/blob/fb078059c4677fb9a15032094a60356de94eabe2/src/saf/data/event_log.py#L186-L201)

The extension lets a small execution and a large execution on the same side have different effects on subsequent order arrivals. We pooled the 20 training days from October 16 through November 12, 2026. The median execution size was **40 shares** on both the passive bid side (511,380 executions) and the passive ask side (561,223 executions). Small executions had at most 40 shares. This gives ten historical source types and the same eight prediction targets. It adds 144 excitation coefficients, two additional sources times eight targets times nine decay rates. Setting the small and large coefficients equal on each side recovers the baseline.

Both models used the same 3,851,978 sampled training event terms, the complete event histories and the exact integrated intensity. The training set contained 64,857,234 events. Forecasts used only events strictly before the prediction time. The daily score sums the log rates at all observed arrivals and subtracts the integrated rates over valid trading time. The primary comparison sums this score for the four new-order targets. Positive gain means a higher held-out log likelihood. The training fit and the size thresholds apply unchanged on held-out dates.

## Validation results

| Validation date | New orders | Bid-side gain (nats) | Ask-side gain (nats) | Gain per 1,000 new orders (nats) |
|---|---:|---:|---:|---:|
| 2026-11-13 | 1,853,769 | +398.16 | +433.57 | +0.449 |
| 2026-11-16 | 2,511,218 | +731.98 | +1,352.49 | +0.830 |
| 2026-11-17 | 2,990,506 | +487.81 | +1,106.31 | +0.533 |
| 2026-11-18 | 2,411,890 | +624.89 | +515.17 | +0.473 |
| 2026-11-19 | 4,204,878 | +1,188.46 | +686.88 | +0.446 |

A join adds a new order at the existing best price. An improvement adds a new bid above the best bid or a new ask below the best ask. On validation, bid and ask joins contributed +3,120.70 and +2,827.11 nats, respectively. Together they accounted for 79% of the gain. Bid improvements gained +310.60 nats across all five days but lost score on November 16 and 17. Ask improvements gained +1,267.31 nats. The outcome measures predictive information about arrivals. A causal effect of trade size would require a different design.

## Pilot and verification

An exploratory October 27 run trained from 09:45 to 13:45 and evaluated the next two hours. The size extension gained 496.86 nats across 178,953 new orders (+2.78 per 1,000). Both pilot models used a constant background for each target because the training window contained no observations in the held-out afternoon bins. October 27 is part of the subsequent 20-day training split.

The reproduced ordinary Hawkes validation score across all eight streams was 1,098.5962 nats/s, matching the team's reported precision. Two independent implementations agreed within 0.000017 nat for each validation date, target and model. [Daily validation scores](daily_additions.csv) · [Validation scores by target and date](addition_types_by_day.csv)

The five final test days have a separate report for use after model selection. [Frozen test results](frozen_test/README.md)
