# Order Flow and Price Prediction across Liquidity Regimes on Nasdaq

This project studies whether clustered order arrivals improve prediction of the **direction of the next mid-price move**, beyond intraday seasonality and queue imbalance, and whether the improvement varies across relative tick sizes and liquidity conditions.

We will reconstruct Nasdaq limit order books, study limit-order placement distances, and compare a Poisson queueing model, a queue-reactive model, and a Hawkes-driven model. A queue-imbalance logistic regression will serve as a predictive benchmark.

**Current status (November 30, 2026):** prototype modules exist for local MBO ingestion, order-book replay, six-stream event classification, basic features, next-mid-price-move labels, a logistic benchmark, Poisson rate estimation, configurable time-bin counts, and counts conditional on pre-event queue sizes. The synthetic test suite has **121 passing tests**. A one-day streaming replay/Poisson pipeline computes valid exposure, event counts, share quantities, mean event sizes, and descriptive comparison plots; see below. Placement scripts compare event and share weights, fit discrete tails, and cross-check ordinary-add references against a separate order-ID ledger; see the [placement findings](#spy-placement-findings-october-27-2026). Classification supports multiple source-message sequences within one `F_LAST` group. Queue-reactive rates are implemented: a streaming pass records state exposure and best-quote arrival counts per (spread group, best-bid size, best-ask size) state, and `models/queue_reactive.py` fits `count / state exposure seconds` with sparse-state fallback and a held-out evaluation. A multivariate Hawkes model (`models/hawkes.py`, sum-of-exponentials kernels, time-of-day baseline, instrument × stream dimensions) fits on the event logs with validation-selected decays and time-rescaling diagnostics. All three arrival models and the logistic benchmark have been fitted on a 30-day SPY sample and scored on held-out validation days (see [SPY 30-day results](#spy-30-day-results-training-and-validation-days)). A shared best-queue simulator (`simulation/next_move.py`) turns each arrival model into next-move forecasts, which are scored against the logistic benchmark on the same validation points (see [next-move forecasts](#held-out-next-move-forecasts)). Independent reconstruction validation remains pending. The research scope and December 1 checkpoint come from `proposal_v2.pdf`; the sections below distinguish current prototypes from the remaining implementation plan.

**Start here:** [Code guide: inputs, outputs, and key classes](docs/code_examples.md). It explains `Order`, `OrderBook`, `Event`, `ReplayStep`, `Label`, `PoissonBin`, and `QueueState`, with one runnable synthetic example connecting the implemented modules. No market-data download is needed.

**Report:** the full paper (`reports/final_paper.ipynb`) and a 3-page progress draft (`reports/draft.ipynb`) are rendered by Quarto to a NeurIPS 2025 PDF (style in `reports/Styles/`, references in `reports/references.bib`) plus an HTML copy. Run `quarto render` from the repo root; it uses the outputs saved in the notebook, so run the cells first or add `--execute`. Quarto needs the project venv: activate `.venv`, or create a git-ignored `_environment.local` containing `QUARTO_PYTHON=/absolute/path/to/.venv/bin/python`.

### One-day replay and Poisson diagnostics

```bash
uv sync
.venv/bin/python scripts/replay_poisson_day.py --date 2026-10-27 --symbol SPY
```

The script discovers the local DBN file, replays from its initial snapshot for book initialization, and analyzes 09:45–15:45 New York time. Session manifests under `data/metadata/databento/*/sessions.csv` supply trading dates and early-close hours. `--input`, `--sessions`, `--start`, `--end`, `--bin-minutes`, and `--output-dir` provide overrides. The analysis ends at the session close on early-close days.

Rates count arrivals at **all price levels**, including both replacement legs, rather than shares or raw `T/F/C` rows. A group's arrivals require a valid pre-group quote (positive bid/ask sizes and prices, with bid below ask). Exposure is the time for which the post-group quote remains valid, including time with no arrivals. Both are clipped to the same analysis window; the input must reach its end. This is a group-level observation mask, not intermediate state conditioning within a multi-message `F_LAST` group.

Share quantities are accumulated separately using the **same event selection, validity mask, and time boundaries**. Each arrival contributes its `Event.record.size` once. An execution uses the fill quantity, with no second cancellation quantity from its linked `C`; replacements keep the old cancellation quantity and new addition quantity in their respective streams. Counts still fit the Poisson event rate; share flows and mean event sizes are additional descriptive statistics.

Outputs under `artifacts/poisson/SPY_2026-10-27/`:

- `summary.json`: six constant session event rates, counts, cumulative shares, shares/second, mean shares/event, coverage, observation policy, and source metadata. Excluded counts and quantities are also retained.
- `time_bins.json`: six counts, valid seconds, fitted event rates, share quantities/rates, mean event sizes, and one-second count Fano factors per time bin.
- `one_second_counts.npz`: six one-second count series (`counts`), share-quantity series (`shares`), and exposure in nanoseconds; partial seconds remain identifiable.
- `lambda_comparison.png`: time-bin rates against the constant session rate.
- `count_distribution.png`: empirical one-second count distributions against a constant Poisson and a mixture fitted within time bins, using fully observed seconds.
- `dispersion.png`: within-bin variance/mean of fully observed one-second counts, with a Poisson reference of 1.
- `share_flow_comparison.png`: time-bin share flows against constant session share flows, measured in shares per valid second.

These are **same-day descriptive fits**, not held-out forecast scores. Overdispersion alone does not establish Hawkes excitation. The pipeline fails on reconstruction/classification errors, source mixing, receive-time regression, or incremental bad-book/bad-receive-time flags. Pre-window clear-book markers with synthetic receive times are still applied. Completing a replay is not an independent comparison against provider best quotes.

#### SPY example: October 27, 2026

This example uses **Nasdaq `XNAS.ITCH` SPY data from 09:45 to 15:45 America/New_York**, a six-hour research window, not the full trading session or consolidated activity across all venues. Replay starts at the beginning of the UTC-dated file to initialize the book and stops after reaching the analysis end. It processed **9,223,857 raw records in 7,083,550 completed groups**, including initialization and pre-window records. The research window has **21,600 valid exposure seconds (100% coverage under the stated quote mask)**. That coverage figure does not independently validate the reconstruction against provider quotes.

The six streams remain the modeling objects. Within each of **24 fifteen-minute windows**, each stream gets its own Poisson rate:

```text
lambda(stream, window) = classified arrival count / valid observed seconds
```

Different streams may have very different rates; Poisson modeling does not require additions and executions to occur equally often. Fitting six marginal rates also does not establish independence between the streams. The table below pools the six-hour window to provide an additional constant-rate reference; these are not the 24 sets of fitted time-bin rates.

| Stream | Arrival count | Constant reference lambda (events/second) |
| --- | ---: | ---: |
| `bid_add` | 1,914,995 | 88.6572 |
| `ask_add` | 1,915,566 | 88.6836 |
| `bid_execution` | 23,210 | 1.0745 |
| `ask_execution` | 22,384 | 1.0363 |
| `bid_cancel` | 1,898,371 | 87.8875 |
| `ask_cancel` | 1,898,737 | 87.9045 |

Counts represent **operations, not shares, distinct orders, or an order's waiting time**. Execution sides refer to the resting order: `bid_execution` means a displayed buy order was filled. A partial fill is one execution event, and one order can have several fills. Standalone trade prints without a displayed resting-order attribution do not enter these six streams. Consequently, 23,210 is not SPY's total daily trade count. See the [Nasdaq normalization rules](https://databento.com/docs/datasets/xnas-itch).

The underlying raw `A` and `F` counts match the reported addition and execution counts. A further [event-origin audit](docs/figures/poisson/SPY_2026-10-27/event_origin_audit.json) splits bid additions into **1,373,030 ordinary (non-replacement) additions** and **541,965 replacement additions**; replacement legs account for about **28.3%** of bid additions. Bid cancellations similarly include **1,356,406 ordinary cancellations** and **541,965 replacement cancellations**. Thus, the large addition/execution ratio is present in the source messages and is not solely explained by replacement handling. These message ratios are not an order execution probability: partial operations, replacements, existing orders at the window boundary, and all-price-level coverage matter. The SEC discusses this distinction in its [market activity methodology](https://www.sec.gov/featured-topics/market-structure-analytics/market-activity-report-methodology).

#### Figure 1: intraday rates versus a constant reference

![Six SPY event rates by 15-minute window, compared with constant rates over the six-hour research window](docs/figures/poisson/SPY_2026-10-27/lambda_comparison.png)

Each panel is one event stream. The horizontal axis is **New York clock time**, and the vertical axis is **arrivals per valid second**. Colored points show the fitted rate in each 15-minute window; the dashed line shows the constant six-hour reference rate.

Activity varies considerably within this day. For example, `bid_add` is **232.01 events/second at 09:45–10:00** and **36.40 at 14:45–15:00**, compared with its six-hour average of 88.66. Bid/ask addition and cancellation rates are close in aggregate, but this does not establish an absence of short-lived directional imbalance or price trends. One day shows time variation; multiple days are needed to establish recurring intraday seasonality.

#### Figure 2: distribution of counts in one-second intervals

![Observed one-second event-count distributions compared with constant Poisson distributions and mixtures of the 24 time-bin Poisson distributions](docs/figures/poisson/SPY_2026-10-27/count_distribution.png)

This figure **pools the fully observed one-second intervals across all 24 windows**. It is not a separate goodness-of-fit plot for each window. All six panels use the same count-based statistic:

- **Horizontal axis:** the integer number of events in one second, such as 0, 1, or 2. It is not elapsed time or an order's time to fill.
- **Vertical axis:** the probability/fraction of one-second intervals with that event count, not a continuous probability density.
- **Observed line:** the empirical count frequencies from the 21,600 fully observed seconds.
- **Gray dashed line:** a Poisson probability mass function using the constant six-hour rate.
- **Purple line:** a time-weighted mixture of the Poisson distributions fitted within the individual windows. At each integer count `k`, it averages the windows' probabilities for that same `k`:

```text
P_mixture(k) = sum over windows b of [weight_b * PoissonPMF(k; lambda_b * 1 second)]
weight_b = fully observed seconds in window b / all fully observed seconds
```

Here every window has 900 fully observed seconds, so each weight is **1/24**. Averaging the probability mass functions is different from averaging the lambdas first; the latter produces the gray constant-rate reference in this fully covered example. These comparisons use the fitting day's data, not held-out observations.

Each panel has its own horizontal range, ending near the empirical 99.5th percentile; the omitted observed tail fraction is annotated. Addition/cancellation counts span hundreds of integers, so their steps look closely packed. Execution counts occupy far fewer integers, making their steps conspicuous. **Every panel is discrete**, including the model curves whose integer probability values are joined by lines.

For `bid_execution`, **66.53% of seconds contain zero events**, compared with **34.15%** under the constant-rate Poisson and **36.99%** under the time-bin mixture. This is evidence that the observed counts are more uneven than these fitted references. It does not mean most orders fill within one second; order waiting times would require linking each order's addition and subsequent fills.

#### Figure 3: dispersion within each time bin

![Variance-to-mean ratios of one-second event counts within each 15-minute window, with a Poisson reference of one](docs/figures/poisson/SPY_2026-10-27/dispersion.png)

For each event stream and 15-minute window, this figure computes **sample variance / sample mean** of the fully observed one-second counts (including zero-count seconds). Under a constant-rate Poisson count model, the population variance equals its mean, so **1** is the reference. The median observed ratios across this day's windows are:

| Operation | Bid median variance/mean | Ask median variance/mean |
| --- | ---: | ---: |
| Addition | 52.5 | 53.0 |
| Execution | 6.0 | 5.5 |
| Cancellation | 51.1 | 51.6 |

The observed overdispersion remains after dividing the day into 15-minute windows. This identifies a limitation of the simple within-window Poisson baseline, not a reason to abandon any of the six event types. Finer time variation, batched activity, state dependence, and event dependence are possible contributors; these plots alone do not identify their causes or prove Hawkes self-excitation. Marginal count distributions also do not test independent increments or cross-stream dependence. No out-of-sample predictive improvement is established here.

#### Figure 4: share quantities alongside event counts

![Six SPY share-flow rates by 15-minute window, compared with constant share flows over the six-hour research window](docs/figures/poisson/SPY_2026-10-27/share_flow_comparison.png)

Each panel now measures **shares per valid second**, rather than events per second. For each stream and window, the additional fields are:

```text
shares = sum of the sizes of eligible classified events
shares_per_second = shares / valid exposure seconds
mean_event_size_shares = shares / arrival count
```

For the same sample, `shares_per_second = lambda * mean_event_size_shares` when the arrival count is positive. An observed stream with no arrivals has zero share flow and an undefined mean event size (`null`). Zero exposure produces an undefined share rate (`null`).

The six-hour SPY example gives:

| Stream | Cumulative shares | Shares/second | Mean shares/event |
| --- | ---: | ---: | ---: |
| `bid_add` | 161,251,705 | 7,465.36 | 84.20 |
| `ask_add` | 165,159,157 | 7,646.26 | 86.22 |
| `bid_execution` | 1,089,529 | 50.44 | 46.94 |
| `ask_execution` | 1,253,730 | 58.04 | 56.01 |
| `bid_cancel` | 160,159,315 | 7,414.78 | 84.37 |
| `ask_cancel` | 163,898,082 | 7,587.87 | 86.32 |

These are **cumulative share quantities attached to operations**, not current queue depth or unique shares. Repeated posting, cancellation, and replacement can repeatedly count the same economic quantity; addition shares are not traded volume. Execution quantities refer only to the displayed resting-order fills in the six streams. Quantity totals also match the separate event-origin audit for this fully covered window.

Poisson lambda remains an **event arrival rate**. We do not fit a Poisson distribution to individual shares or assume that shares arrive independently. A model of cumulative share volume would additionally need a model for event sizes (the marks attached to arrivals). Figures 2 and 3 continue to use event counts, and this quantity extension does not change their meaning.

The [aggregate summary](docs/figures/poisson/SPY_2026-10-27/summary.json) and [time-bin results](docs/figures/poisson/SPY_2026-10-27/time_bins.json) accompany this figure snapshot. Raw DBN files and the full generated artifact directory remain local. Before using these fitted rates in a best-queue price simulator, agree on the eligible price levels, price-improving additions, replacement policy, and event-size treatment; the current all-level counts are a descriptive baseline.

### Placement-distance preview

```bash
.venv/bin/python scripts/placement_distance.py --date 2026-10-27 --symbol SPY
```

This compact script reuses ingestion, classification, and replay. For each eligible addition it computes `best_bid_before - price` on the bid side and `price - best_ask_before` on the ask side. The default unit is **USD**, not seconds. Optional `--tick-size 0.01` converts to ticks only when all observed distances align with that caller-supplied price grid; the script does not infer or verify the venue's regulatory tick size. Session/input/output overrides match the Poisson script.

Replay's opt-in `capture_event_quotes=True` derives a reference before each complete native Nasdaq source message in original record order, including earlier source-message updates inside the same `F_LAST` group. A replacement addition uses the quote before its entire `C/A` message. Public `ReplayStep.quote_before` and `quote_after` retain their group-level meanings. These intermediate references are reconstructed source-message states, not additional provider-confirmed `F_LAST` quotes. Invalid references are excluded and counted; snapshots are not placement samples.

Outputs under `artifacts/placement/SPY_2026-10-27/`:

- `placement_distance.png`: ordinary/replacement rows, with signed placement frequencies on the left and positive-distance conditional CCDFs on the right. Bid/ask are overlaid. Left panels show central observations with displayed mass annotated; right panels retain the full positive tail.
- `summary.json`: counts of improving (`distance < 0`), at-best (`distance = 0`), and deeper (`distance > 0`) additions, plus exclusions and the reference policy.
- `distance_histogram.json`: exact distance frequencies in integer `1e-9 USD` units for subsequent fitting. Each addition contributes one observation, regardless of its share size or order lifetime.

For added share quantities, run:

```bash
.venv/bin/python scripts/placement_distance.py --date 2026-10-27 --symbol SPY --weighting shares
```

This writes a separate preview under `artifacts/placement/SPY_2026-10-27/shares/`. Each eligible addition contributes its full `size`, so the left panels show added shares at each distance and the right panels show the fraction of positive-distance added shares at or beyond each distance. The central plotted range is selected by share mass. Summaries, exclusions, and histogram weights are in shares. Ordinary and replacement additions remain separate; replacement weights use the full new size, including re-posted shares. These are cumulative added quantities, not resting depth or unique shares. Existing event-weighted outputs and tail fits are preserved; this command performs no fitting.

This script is a distribution preview; tail fitting is a separate step below. Cross-instrument analysis and formal goodness-of-fit testing remain pending.

To audit ordinary-add placements, run `.venv/bin/python scripts/audit_placement.py --date 2026-10-27`. A separate order-ID ledger maintains live-order counts by price and uses heaps to obtain pre-message best prices. It checks all eligible ordinary additions against replay references and compares the recomputed event/share histograms with the saved results. `ordinary_add_audit.json` also summarizes the $0.35–$0.45 and $1.90–$2.10 bands, with raw-message examples and supporting resting orders. This checks implementation consistency on the same feed; it does not replace validation against independent vendor quotes or identify traders behind different order IDs.

### Event-weighted placement-tail MLE

```bash
.venv/bin/python scripts/fit_placement_tails.py --date 2026-10-27
```

This script reads `distance_histogram.json` without replaying the book. It fits ordinary `bid_add` and `ask_add` separately, with **one observation per addition**, not share weights. The default `--price-step 0.01` is an explicitly checked USD measurement grid, not an inferred regulatory tick. Positive distances must align exactly; no rounding is applied.

To fit the added-share histogram instead, run `.venv/bin/python scripts/fit_placement_tails.py --date 2026-10-27 --weighting shares --power-law-only`. This maximizes `sum(added_shares_at_distance * log(model_probability))`, reads and writes under `shares/`, and labels plots and totals in shares. Share plots show the full observed positive-distance CCDF, with the fitted curve beginning at its selected cutoff. Histogram metadata must match `--weighting`. `--min-tail` is a threshold on total histogram weight: events in the default mode, added shares in share mode. Shares from one addition are not independent observations; the fit is a descriptive share-weighted likelihood, with no independence-based uncertainty estimates. Omit `--power-law-only` to retain the alternative models. To compare both sides over all positive distances, add `--xmin 0.01 --output-dir artifacts/placement/SPY_2026-10-27/shares/xmin_001`.

For each observed candidate cutoff with at least `--min-tail 1000` total histogram weight and two distinct distances, it computes the discrete power-law MLE and KS discrepancy. It selects the cutoff with minimum KS, excluding numerical-boundary fits. Unless `--power-law-only` is supplied, at that same cutoff and on exactly the same observations it fits a discrete exponential (shifted geometric) and a rounded lognormal conditional on the cutoff. The likelihood sums each distance's log probability times its histogram weight, without expanding millions of rows. Optional `--xmin 0.50` fixes the cutoff for a sensitivity check; `--groups` can select other stored groups, including replacements.

Outputs alongside the histogram:

- `tail_fit.png`: Bid/Ask CCDFs with fitted models. The curves retain the preview's `P(D >= d | D > 0)` normalization: conditional model tails are multiplied by the observed weighted fraction above the cutoff. Event plots zoom to the fitted tail; share plots retain the full observed positive-distance range. Predictions below the empirical plotting floor are clipped.
- `tail_fit.json`: cutoff scan, tail count/fraction, parameters, log likelihood, KS, AIC/delta-AIC, and raw log-likelihood differences relative to the power law (positive means the alternative scores higher). Numerical parameter limits and boundary flags are recorded. Large-sigma lognormal fits can be nearly power-law shaped; the corresponding flag diagnoses weak shape identification, not significance.

The SPY pilot selects a cutoff of **$0.38** on each side, retaining **495,635 Bid** and **495,057 Ask** ordinary additions. Estimated discrete power-law exponents are about **11.97** and **12.08**, with KS discrepancies around **0.16**. This cutoff lies near a dense placement cluster. These estimates are a likelihood compromise over that selected sample, not evidence of a well-fitting power-law tail. The lognormal is flagged as near its power-law-shaped limit. AIC is a same-sample, cutoff-conditional comparison; it does not account for cutoff-search uncertainty or order-flow dependence. Bootstrap goodness-of-fit p-values, confidence intervals, dependence-aware uncertainty, held-out confirmation, and cross-instrument stability have not been implemented.

### SPY placement findings: October 27, 2026

The following snapshots use the same **09:45–15:45 New York window, XNAS.ITCH venue, `ts_recv` clock, and pre-source-message references** described above. Distance is measured in USD from the same-side best quote before the arriving message. Negative distances improve the best price, zero joins it, and positive distances enter deeper in the book. Ordinary additions exclude recognized same-message `C/A` replacements; replacement additions are shown separately.

| Addition group | Events | Cumulative added shares |
| --- | ---: | ---: |
| Ordinary bid | 1,373,030 | 126,883,161 |
| Ordinary ask | 1,390,101 | 131,478,442 |
| Replacement bid | 541,965 | 34,368,544 |
| Replacement ask | 525,465 | 33,680,715 |

These are arrival operations and their sizes. Replacements contribute their full new size, including re-posted shares. Neither column measures unique economic orders or time-averaged resting depth. See the [event summary](docs/figures/placement/SPY_2026-10-27/event_summary.json) and [share summary](docs/figures/placement/SPY_2026-10-27/share_summary.json).

#### Placement figure 1: where additions arrive, weighted by events

![Event-weighted SPY placement distances: ordinary additions above, replacement additions below; signed frequencies on the left and positive-distance cumulative tails on the right](docs/figures/placement/SPY_2026-10-27/placement_event_weighted.png)

Each addition contributes one observation. The left panels show fractions of additions at each signed distance; the right panels show `P(D >= d | D > 0)`. Ordinary additions concentrate at the best quote and around **$0.38–$0.43** behind it. Replacement additions have pronounced concentrations near **$7, $19, $23, and $30–$31**. Replacement distance is the new price's distance from the best quote, not the size of the price change from the old order.

#### Placement figure 2: where added shares arrive

![Share-weighted SPY placement distances: added shares at each distance on the left, and the fraction of positive-distance added shares at or beyond each distance on the right](docs/figures/placement/SPY_2026-10-27/placement_share_weighted.png)

Each addition now contributes its share size. The left panels display **actual cumulative added shares per distance**; the right panels normalize by all added shares at positive distances. The left-panel ranges in both figures are chosen to show approximately the central 99% of the respective weight, so they can differ between events and shares. Displayed mass is annotated; the right panels retain the complete positive tail.

The raw-message audit explains two interesting features:

- **A persistent 40-share concentration:** the inclusive **$0.35–$0.45** band contains **501,154 ordinary bid additions** and **505,316 ordinary ask additions**. Exactly 40 shares account for **99.25%** of those bid events and **97.23%** of those ask events. Both sides have arrivals in this band in every one of the window's **360 one-minute intervals**. The pattern has regular order sizes and persists through the window; the data does not identify its trader or strategy.
- **A much larger size around $2:** the inclusive **$1.90–$2.10** band contains only **2,794 bid events** and **3,006 ask events**, but contributes **5,903,454 bid shares** and **6,391,883 ask shares**. Mean sizes are **2,112.90** and **2,126.37 shares**, with 2,000- and 4,000-share orders accounting for most events. This band becomes more prominent under share weighting.

For example, a 40-share bid arrived at **$767.37** when the pre-message best bid was **$767.77**, giving distance **$0.40**. A separate 2,000-share bid at **$765.60**, against a best bid of **$767.67**, gives **$2.07**. These examples and the resting orders supporting their reference quotes are retained in the [ordinary-add audit](docs/figures/placement/SPY_2026-10-27/ordinary_add_audit.json).

The audit checked **all 2,763,131 ordinary additions** using a separate live-order ledger with a different method for obtaining best prices. It found **zero reference/classification discrepancies**, and its recomputed event and share histograms exactly matched the saved results. This supports implementation consistency on the raw feed. It does not independently validate that feed's quotes or establish why the concentrations arise. All order IDs within each inspected band were distinct; distinct IDs do not identify distinct traders or independent decisions.

#### Placement figure 3: event-weighted tail fits

![Event-weighted ordinary SPY addition tails compared with discrete power-law, exponential, and rounded-lognormal maximum-likelihood fits](docs/figures/placement/SPY_2026-10-27/tail_event_weighted.png)

Each side's three models use the same tail selected by minimum power-law KS, starting at **$0.38**. The power-law and lognormal curves nearly overlap, while neither reproduces the observed distant-tail structure. The dense near-cutoff cluster dominates this fit. A minimum KS or the lowest AIC among alternatives does not establish an adequate power-law description. [Fit results](docs/figures/placement/SPY_2026-10-27/event_tail_fit.json) and [left-cutoff sensitivity plot](docs/figures/placement/SPY_2026-10-27/tail_event_cutoff_sensitivity.png) accompany the snapshot; moving the tested event-weighted cutoffs left did not reduce KS.

#### Placement figure 4: share-weighted power law from one cent

![Share-weighted SPY ordinary-addition distributions and power-law MLE fits, both starting at a fixed distance of one cent](docs/figures/placement/SPY_2026-10-27/tail_share_weighted_xmin_001.png)

The weighted objective is `sum(added_shares_at_distance * log(model_probability))`, with **$0.01 fixed as the cutoff on both sides**. Black is the observed share-weighted CCDF; blue is the fitted power law.

| Ordinary side | Probability-mass exponent alpha | Share-weighted KS |
| --- | ---: | ---: |
| Bid | 1.424 | 0.121 |
| Ask | 1.418 | 0.143 |

The fitted curves substantially overestimate added-share mass at distant prices and do not reproduce the steps. Here `alpha` describes `p(d) proportional to d^(-alpha)` on the discrete price grid; its asymptotic CCDF exponent is `alpha - 1`. It should not be compared directly with a paper's CCDF exponent. Shares within an order are not independent observations, and this fit has no independence-based uncertainty estimates. [Fixed-cutoff results](docs/figures/placement/SPY_2026-10-27/share_tail_fit_xmin_001.json).

#### Placement figure 5: automatic share-weighted cutoff selection

![Full observed share-weighted SPY ordinary-addition distributions, with power-law fits beginning at their automatically selected cutoffs](docs/figures/placement/SPY_2026-10-27/tail_share_weighted_auto.png)

Minimum weighted KS selects **$0.01 for bid** and **$2.05 for ask**. The ask fit has `alpha = 1.894` and `KS = 0.134`, but uses only **224,280 shares, or 0.26% of positive-distance ask share flow**, from **1,241 additions**. Its score describes this selected tail, not the whole ask distribution. KS values under different weights or cutoffs refer to different target distributions and are not directly a measure of improvement over the event-weighted fit. [Automatic-cutoff results](docs/figures/placement/SPY_2026-10-27/share_tail_fit_auto.json).

#### Placement figure 6: replacement share-weighted tails

![Share-weighted SPY replacement-addition distributions and their automatically selected power-law tail fits](docs/figures/placement/SPY_2026-10-27/tail_replacement_share_weighted.png)

Selected cutoffs are **$19.06 bid** and **$19.10 ask**, with exponents **3.814** and **3.795** and KS discrepancies **0.401** and **0.398**. A single power law also leaves large discrepancies for these concentrated replacement distributions. Their fitted ranges and quantities are recorded in the [replacement fit results](docs/figures/placement/SPY_2026-10-27/replacement_share_tail_fit.json).

These one-day results distinguish **order placement**, **added share flow**, and **resting book shape**. CFM's [Potters–Bouchaud study](https://www.cfm.com/wp-content/uploads/2022/12/199-2002-more-statistical-properties-of-order-books-and-price-impact.pdf) studies SPY/QQQ/MSFT incoming-order distances in Figure 1 and average resting depth in Figure 2; the latter is not our cumulative added-share histogram. The [Bouchaud–Mezard–Potters study](https://www.cfm.com/wp-content/uploads/2022/12/255-2002-statistical-propertes-of-stock-order-books-empiricals-results-and-model.pdf) separately analyzes order frequencies and size conditional on distance, and uses a shifted power-law form for placement. Our current pure-power-law fits do not reproduce all those definitions or establish or rule out power-law behavior across days. Independent quote checks, multi-day stability, and shifted/truncated alternatives remain follow-up work.

### SPY 30-day results (training and validation days)

**Sample.** Nasdaq `XNAS.ITCH` SPY MBO, 30 sessions from 2026-10-16 to 2026-11-27 (11-27 is a half day), 09:45–15:45 New York time. `configs/spy_30d.csv` splits them chronologically into 20 training days (10-16 to 11-12), 5 validation days (11-13 to 11-19) and 5 test days (11-20 to 11-27). The split is provisional, and test days are never loaded. Every day has 100% valid-quote coverage under the stated mask, and all per-day cross-checks pass.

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

#### Held-out next-move forecasts

Each arrival model drives one shared simulator of the best queues from the observed book at a validation grid point until the first mid-price change, giving P(next move up). Paths use the model's intensities (Hawkes paths start from the observed excitation) and shared rules: joins add shares, executions and cancellations remove a fraction of the own queue drawn from training events in the same stream and queue bucket, and emptying a queue or improving the quote ends the path. Scored on 20,000 validation points (4,000 per day, 1,000 paths each), the same points for every model:

| Forecast | Log loss | AUC | Gain vs. imbalance (nats) | 95% CI, resampling days | Days better |
|---|---:|---:|---:|:---:|:---:|
| Base rate | 0.6931 | — | −0.0108 | [−0.0146, −0.0070] | 0/5 |
| Logistic: imbalance (benchmark) | 0.6823 | 0.587 | — | — | — |
| Logistic: + context + flow | 0.6821 | 0.587 | 0.0002 | [−0.0004, 0.0010] | 3/5 |
| Simulated: Poisson time of day | 0.6885 | 0.584 | −0.0061 | [−0.0085, −0.0038] | 0/5 |
| Simulated: queue-reactive × time of day | 0.7273 | 0.585 | −0.0450 | [−0.0511, −0.0386] | 0/5 |
| Simulated: Hawkes | 0.6847 | 0.585 | −0.0024 | [−0.0041, −0.0007] | 0/5 |

No simulated forecast beats the imbalance benchmark; Hawkes comes closest (0.35% worse log loss), and Hawkes and Poisson still beat the base rate. All models rank points about equally well, so the gap is calibration: queue-reactive forecasts respond far too strongly to imbalance (0.19 and 0.82 at the extremes, against observed frequencies of about 0.34 and 0.66), and all three simulators lean slightly upward (mean forecast 0.513–0.523 against an up-rate of 0.500). Monte Carlo noise adds about 0.0005 nats. Forecasts are saved to `artifacts/spy_30d/forecasts_validation.parquet`; see notebook sections 7–8.

**Findings.**

- **Excitation dominates.** Almost all the Hawkes gain sits at the 0.3 ms timescale. The strongest links are trades exciting the opposite side of the book: an aggressive buy triggers about 1.3 bid joins, 0.6 bid improvements and 0.6 bid cancels. The branching matrix's spectral radius is 0.97 (near-critical), and about 96% of events are attributed to excitation. Time-rescaling KS statistics fall from 0.28–0.44 (Poisson) to 0.04–0.09. Executions remain overdispersed (residual variance 1.7–2.0). The six-stream all-level model behaves the same way: spectral radius 0.98, and KS falls from 0.36–0.59 to 0.06–0.17.
- **Queue state matters most through the spread.** At 1 tick, executions are several times more frequent and cancellations rise about threefold with own-queue size. Joins depend on both queue sizes. Cancellations depend more on time of day than on queue state.
- **Next mid move is weakly predictable.** Queue imbalance improves validation log loss by 1.6% over the base rate (5/5 days). Spread context and recent order flow add 0.07%. The up-move probability rises from 0.35 to 0.65 across the imbalance range, steeper at the extremes than a linear logistic term allows.
- **Counts are strongly overdispersed.** The within-bin Fano factor is about 60 for additions and cancellations and about 6.5 for executions. Day-to-day activity varies about 8×, more than intraday seasonality, and the validation days are busier than most training days.
- **Placement distances are not power-law tailed.** About 59% of behind-the-best additions sit at 32–46 ticks, with further fixed-offset clusters near 180, 550, 2,000 and 5,500 ticks. KS tests reject the fitted tails (bid xmin 6,170, α 2.48; ask xmin 1,380, α 2.54), which in any case cover under 0.1% of additions.

**Execution size and new limit orders.** We extended the SPY Hawkes model by allowing small and large executions to affect subsequent arrivals differently. The median execution size over 20 training days was 40 shares on each side, so we used ≤40 versus >40 shares and froze both models before scoring. The extension improved the log likelihood for new orders at or inside the best quotes on all five validation days and all five test days, gaining 0.539 and 0.541 nats per 1,000 new orders, respectively. On every test day, scores improved for orders joining either best quote but fell for orders raising the best bid. [Method and daily results](https://github.com/RyanHou0303/safproject/tree/68e9e8af7a5f2f6b5e43ad66bcb6fa8ae39e0fc5/docs/results/spy_execution_size)

### Implementation progress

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

### Where we continue next

**Decisions needed (team):**

1. Placement clusters: model them as point masses on a smooth background, exclude them, or restrict the tail study to 1–30 ticks.
2. Queue-reactive buckets: 8 per side is recommended (the gain flattens after 8); the current notebook fit uses 7. Also decide whether replacement legs and multi-level sweep fills belong in the best-quote streams.
3. Hawkes decay set for simulation: "3 fast" (0.3 ms–0.3 s) loses under 0.2% of the likelihood for half the parameters. Also decide whether to enforce stability, since fits are near-critical.

The 20/5/5 split is confirmed (November 30, 2026). Test days stay unloaded until model choices are frozen.

**Done:** the shared queue simulator (`simulation/next_move.py`) and the common forecast table and evaluation (notebook sections 7–8); see [next-move forecasts](#held-out-next-move-forecasts).

**Implementation, in order:**

1. **Simulator calibration.** Every simulated forecast ranks points as well as the benchmark (AUC about 0.585) but loses on calibration: queue-reactive is overconfident, all three simulators lean up (mean 0.513–0.523 vs. a 0.500 up-rate), and simulated delays (41–130 ms) miss the observed 96 ms. Because the problems are shared, check the shared rules first (removal-size draws and the queue-depletion rule), then consider recalibrating forecasts across validation days.
2. **Model refinements that the diagnostics point to:**
   - a Hawkes baseline that depends on queue state (combining the queue-reactive and Hawkes effects, which capture different structure);
   - a day-level intensity scale for the baseline (activity shifts about 8× across days);
   - size marks or a sweep-aware treatment for executions, whose residuals remain overdispersed;
   - a nonlinear imbalance term for the logistic benchmark.
3. **More instruments.** Process QQQ and other relative-tick-size regimes with `scripts/process_days.py --symbol ...`, then fit jointly by adding them to `HAWKES_SYMBOLS` (dimensions are instrument × stream).
4. **Pipeline hygiene.**
   - Move the slow Hawkes fits (about 70 min for the all-level model) into a script that caches results for the notebook.
   - Independently validate a reconstructed day against provider best quotes.
5. **Final test run.** Freeze model choices, then score the five test days (November 20–27) once.

### Event streams and the remaining data contract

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

## 1. Scope and research questions

| Item | Scope from the proposal |
| --- | --- |
| Data source | Databento Nasdaq TotalView-ITCH market-by-order data |
| Instruments | SPY, QQQ, and four stocks selected using training-period spreads, displayed depth, and event rates to span relative tick sizes |
| Sample | Number of trading days to be decided; the proposal suggests 60 |
| Analysis window | 09:45-15:45, America/New_York |
| Split | Chronological train/validation/test split; the proposal suggests 40/10/10 |
| Stage 1 | Placement-distance tail estimation and cross-instrument comparisons |
| Stage 2 | Poisson and queue-reactive intensity estimation and queue simulation |
| Stage 3 | Six-dimensional exponential-kernel Hawkes estimation, diagnostics, and simulation |
| Evaluation | Brier score, log loss, calibration, and day-block bootstrap intervals |

### What the Databento data looks like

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

## 2. End-to-end workflow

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
    Logistic --> Evaluation["Common forecast evaluation<br/>Brier, log loss, calibration, day bootstrap<br/>Notebook prototype"]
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

## 3. Repository layout and remaining files

The tree below is the target layout and includes both existing files and planned modules. Refer to the progress table for implementation status. Keep reusable logic in `src/saf/`, executable orchestration in `scripts/`, and exploration in notebooks. An installable package is the target; current commands use `PYTHONPATH=src`.

```text
safproject/
├── README.md
├── pyproject.toml                 # Package metadata, dependencies, developer tools
├── uv.lock                       # Locked dependency versions managed by uv
├── .gitignore                    # Local credentials, environments, data, generated runs
├── .env.example                  # Variable names only; no real credentials
├── configs/
│   ├── project.yaml              # Dates, instruments, sessions, splits, paths, seed
│   ├── models.yaml               # Rate bins, state bins, Hawkes candidates, fitting settings
│   └── evaluation.yaml           # Forecast grid, simulation budget, censoring, bootstrap
├── docs/
│   ├── proposal_v2.pdf            # Team copy of the original proposal
│   ├── code_examples.md           # Existing: input/output guide and runnable synthetic example
│   ├── decisions.md              # Frozen conventions and reasons for changes
│   ├── data_dictionary.md        # Schemas, units, event mapping, timestamp conventions
│   └── experiment_log.md         # Run IDs, configurations, outcomes, known limitations
├── data/                         # Local/shared storage; large files excluded from Git
│   ├── raw/                      # Original MBO files, unchanged
│   ├── metadata/                 # File inventory, calendar, symbol selection, quality summaries
│   └── processed/
│       ├── events/               # Canonical classified order events
│       ├── quotes/               # Best quotes after complete exchange events
│       ├── queues/               # Displayed sizes and order counts by price level
│       ├── features/             # Past-only predictors and regime assignments
│       └── forecasts/            # Common forecast times, labels, and censoring flags
├── src/saf/
│   ├── __init__.py
│   ├── config.py                 # Load and validate configuration; resolve paths
│   ├── data/
│   │   ├── __init__.py
│   │   ├── ingest.py             # Read DBN/MBO data; retain source metadata and ordering
│   │   ├── book.py               # Orders, price levels, queue state, and message application
│   │   ├── events.py             # Link execution records; derive canonical event streams
│   │   ├── replay.py             # Source-specific replay, event grouping, before/after quotes
│   │   ├── binning.py            # Existing: six event counts per configurable time bin
│   │   ├── state_events.py       # Existing: time-bin counts by pre-event best queue sizes
│   │   ├── validate.py           # Book invariants, data-quality checks, daily summaries
│   │   └── storage.py            # Parquet schemas, partitioning, reads, and writes
│   ├── features.py               # Placement distances, imbalance, time-of-day, liquidity
│   ├── labels.py                 # Shared forecast grid and next-mid-price-move labels
│   ├── regimes.py                # Training-fitted liquidity definitions and transitions
│   ├── tails.py                  # Tail MLE, alternative fits, and stability comparisons
│   ├── models/
│   │   ├── __init__.py
│   │   ├── imbalance.py          # Logistic benchmark
│   │   ├── poisson.py            # Time-of-day arrival intensities
│   │   ├── queue_reactive.py     # State-conditioned arrival intensities
│   │   └── hawkes.py             # Recursive likelihood, fitting, and residual diagnostics
│   ├── simulation/
│   │   ├── __init__.py
│   │   ├── rules.py              # Shared event marks, queue updates, and price-change rules
│   │   ├── engine.py             # Simulation until the next mid-price change
│   │   └── thinning.py           # Ogata thinning for Hawkes event generation
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py            # Brier score, log loss, and calibration
│       ├── bootstrap.py          # Paired resampling of whole trading days
│       └── plots.py              # Consistent figures for diagnostics and final results
├── scripts/
│   ├── 01_prepare_data.py        # Inventory raw files, map symbols, create split manifest
│   ├── 02_reconstruct_books.py   # Replay, validate, and export events/quotes/queues
│   ├── 03_build_features.py      # Features, regime labels, and forecast table
│   ├── 04_fit_tails.py           # Stage 1
│   ├── 05_fit_baselines.py       # Logistic, Poisson, and queue-reactive fitting
│   ├── 06_fit_hawkes.py          # Hawkes candidates, validation selection, diagnostics
│   ├── 07_predict.py             # Common simulation and benchmark predictions
│   └── 08_evaluate.py            # Metrics, uncertainty intervals, tables, and figures
├── notebooks/
│   ├── 01_data_quality.ipynb
│   ├── 02_placement_tails.ipynb
│   └── 03_model_diagnostics.ipynb
├── tests/
│   ├── fixtures/                 # Small synthetic message sequences with known answers
│   ├── test_book.py
│   ├── test_events.py
│   ├── test_replay.py
│   ├── test_labels.py
│   ├── test_models.py
│   ├── test_simulation.py
│   └── test_evaluation.py
├── artifacts/                    # Generated files under artifacts/<run_id>/
│   └── <run_id>/
│       ├── config/               # Resolved configuration and environment record
│       ├── models/               # Parameters, training summaries, diagnostic outputs
│       ├── predictions/          # Model probabilities on the common forecast IDs
│       ├── tables/               # Quality, tail, score, and bootstrap summaries
│       └── figures/              # Report-ready plots
└── reports/
    ├── checkpoint.md              # December 1 progress, evidence, blockers, next steps
    ├── final_report.md            # Methods, results, interpretation, limitations
    └── presentation.pdf           # Final slides exported by the team
```

Each subpackage needs its own `__init__.py`. Create files as their work begins; empty placeholders are not completed deliverables. Data and generated artifacts can live outside the repository through configured paths.

## 4. Implementation stages and completion criteria

### Step 0: Freeze the experiment and set up the repository

**Create first:** `pyproject.toml`, `.gitignore`, `.env.example`, the three configuration files, `docs/decisions.md`, and `docs/data_dictionary.md`.

- Choose the trading dates and chronological train/validation/test split, then record them in `data/metadata/splits.csv`. The final sample size is not fixed. Use the same dates for all instruments and record a policy for shortened sessions and missing days.
- Fix SPY and QQQ. Select the other four stocks from a documented candidate universe using training-period information only. Save the selection statistics in `data/metadata/instrument_selection.csv`.
- Record how relative tick size is measured. A proposed definition is tick size divided by a training-period reference mid-price; retain spread-in-ticks, depth, and event-rate summaries alongside it.
- Define liquidity regimes using observable spread, depth, and recent event rates. Fit thresholds on training data. Define transition windows using current and past observations, with the lookback and thresholds recorded in configuration.
- Choose the forecast grid, model event scope, order-size treatment, simulator price rules, Hawkes history initialization, and fitting units before comparing models.
- Establish a supported Python environment and record exact dependency versions after the first working pilot.

**Done when:** all team members can use the same configuration, data schema, and small synthetic fixture, and can identify which choices remain open.

### Step 1: Ingest data and reconstruct the books

**Implement:** `ingest.py`, `book.py`, `events.py`, `replay.py`, `validate.py`, `storage.py`, and scripts `01`-`02`. The first four have prototype implementations; the full completion criteria below are still pending.

1. Inventory raw files with symbol, date, source, coverage, file size, and checksum. Keep raw files unchanged.
2. Load enough history to initialize the book correctly before 09:45. Replay from a valid snapshot or the required earlier session history; filtering raw messages to 09:45 first can leave resting orders missing.
3. Retain original record order and sequence metadata. Do not reconstruct by sorting on timestamps alone. Maintain separate books by instrument and publisher.
4. Apply adds, modifications, cancellations, and book clears according to the normalized feed semantics. Emit quote and queue observations only after a complete event boundary.
5. Link trade/fill information to its book updates, classify execution-related reductions separately from true cancellations, and retain an audit trail to the original records.
6. Export canonical events, quotes, and queues to Parquet, partitioned by symbol and trading date.
7. Save daily validation counts, excluded intervals, and failure examples. Investigate failures before running the full sample.

**Feed detail:** Databento's normalized `T` and `F` records do not themselves update the resting book; associated cancel records perform the reduction. Applying both as reductions would remove volume twice. Inspect book state after `F_LAST`, including when that flag appears on a non-mutating record. These conventions are documented in [Databento's order-state example](https://databento.com/docs/examples/order-book/order-tracking). Map executions to the **resting side**, because trade and fill side fields have different meanings; see the [field conventions](https://databento.com/docs/conventions/common-fields-enums-types).

**Required checks:** nonnegative order/queue sizes; level totals equal the sum of resting orders; correct partial/full removal; known-order references or documented recovery; valid resets; no unexplained crossed quotes at completed event boundaries; and one execution classification per eligible resting-order fill. Sequence checks must respect the provider's channel and normalization conventions.

**Done when:** synthetic cases pass, a real instrument-day replays consistently, available same-venue quote checks agree, and quality summaries explain remaining exclusions. Nasdaq-only quotes should be checked against a compatible venue reference.

### Step 2: Build common features, regimes, and labels

**Implement:** `features.py`, `labels.py`, `regimes.py`, and script `03`.

- Compute bid/ask prices, spread in ticks, displayed queue sizes, event rates, and time-of-day features.
- Compute queue imbalance as `(bid_size - ask_size) / (bid_size + ask_size)` using the same depth definition for every model. Mark zero-depth or invalid states explicitly.
- For each eligible limit addition, compute placement distance from the **pre-event** same-side best quote. Proposed signed ticks: `(best_bid_before - order_price) / tick_size` for bids and `(order_price - best_ask_before) / tick_size` for asks. Positive values are away from the best quote, zero is at the best, and negative values improve the quote. Analyze positive-distance tails separately from zero and negative observations.
- Assign liquidity regimes using frozen training thresholds and past-only inputs. Keep instrument-level tick-size groups separate from time-varying liquidity regimes.
- Build one forecast table from valid completed book states. A proposed starting grid is one second, using the latest fully observed state at or before each grid time; choose the final grid using pilot runtime and validation data.
- At each forecast time, define `y_up = 1` if the first subsequent mid-price change is upward and `0` if downward. Save its time. No observed change before 15:45, or an intervening invalid interval, produces a censored row rather than a downward label.
- Keep forecasts and their outcomes inside their day, analysis window, and split. Preserve censored rows for coverage reporting, with the same scoring mask for every model.

**Done when:** all models can consume identical forecast IDs and labels; changing future records cannot change earlier features; and tests cover ties, invalid intervals, session boundaries, and no-move cases.

### Step 3: Estimate placement-distance tails

**Implement:** `tails.py` and script `04`; use notebook `02` for exploration.

1. Summarize positive placement distances by instrument, side, and week.
2. Fit a power-law tail by maximum likelihood with an explicitly selected lower cutoff. Use a likelihood consistent with discrete tick distances.
3. Compare against alternatives such as exponential and lognormal tails over the same support. Record sample counts, cutoff, estimates, uncertainty, fit diagnostics, and comparison method.
4. Check stability across instruments, sides, and training weeks. Freeze analysis choices before using held-out periods for confirmation.
5. Export complementary cumulative distribution plots and a cross-instrument parameter table.

**Done when:** the comparisons can be reproduced from processed events without manually editing a notebook. A straight line on a log-log plot is not sufficient evidence of a power law.

### Step 4: Fit the logistic, Poisson, and queue-reactive baselines

**Implement:** `imbalance.py`, `poisson.py`, `queue_reactive.py`, event binning/exposure preparation, shared simulation rules, and script `05`. Logistic, Poisson, and queue-reactive fits with valid exposure exist, and the shared simulator lives in `simulation/next_move.py`. Script `05` remains to be written.

- **Logistic benchmark:** fit the probability of an upward move from queue imbalance. Use validation data for any regularization choice. Optionally report a second benchmark with time-of-day controls, clearly labeled.
- **Poisson model:** estimate each event type's rate by time-of-day bin as event count divided by valid exposure time.
- **Queue-reactive model:** estimate event intensities conditional on the chosen queue state. Use time spent in each state as the denominator, with training-defined bins and an explicit sparse-state fallback.
- Give the arrival models the same time-of-day controls where feasible, so a clustering comparison does not merely reflect different seasonality treatment.
- Estimate shared size, placement, and target-order distributions on training data. Document any model-specific departure.
- Simulate each arrival model through the same queue engine and save both predictive outputs and simulation diagnostics.

**Done when:** each baseline produces valid probabilities on the pilot forecast table, queue sizes remain valid in simulation, and all shared simulation assumptions are recorded.

### Step 5: Fit and diagnose the Hawkes model

**Implement:** `hawkes.py`, `thinning.py`, and script `06`.

Use six event streams: **bid additions, ask additions, bid executions, ask executions, bid cancellations, and ask cancellations**. Execution side always means the resting queue being depleted.

1. Build all six streams from the canonical event classification. Freeze the eligible price levels and treatment of modifications, simultaneous records, and execution fragments. Use the same event population for Poisson and queue-reactive estimation.
2. Fit a six-dimensional exponential-kernel Hawkes model with recursive maximum-likelihood calculations. Record the kernel normalization and parameter units.
3. For each candidate decay specification, estimate the remaining parameters on training data. Select the decay specification using validation data and a predeclared criterion. Do not optimize parameters on the test set.
4. Use a documented baseline seasonality specification. Enforce nonnegative valid intensities and a stability constraint appropriate to the chosen kernel normalization; report convergence and stability diagnostics.
5. Reset histories across independent sessions and invalid gaps, or initialize from a documented pre-window history. Account consistently for excluded intervals in both event counts and likelihood exposure.
6. Run time-rescaling diagnostics, inspect residual dependence, and check fitted rates and simulated clustering against observed training/validation behavior.
7. Generate arrivals with Ogata thinning and pass them to the common simulator.

**Done when:** a pilot fit converges, the likelihood agrees with an independently computed small example, diagnostics are saved, and simulations produce valid queues with plausible event activity.

### Step 6: Generate comparable predictions

**Implement:** `simulation/rules.py`, `simulation/engine.py`, and script `07`.

- Initialize every simulated forecast from the same observed book state. Initialize Hawkes excitation from history available at that time.
- Simulate until the first mid-price change and estimate the upward probability from repeated paths. Choose the path budget on the pilot and record Monte Carlo uncertainty.
- Share event-size sampling, placement, target-order selection, queue depletion, price improvement, and price-reset rules across arrival models. If the simulated book is truncated, replacement depth must come from simulated state or a training-fitted rule.
- Set a common time/event cap, probability-smoothing rule, and policy for unfinished paths before evaluation. Report unfinished-path and failed-forecast rates; use any fallback consistently and never silently drop a model's difficult rows.
- Save a row for every expected forecast/model pair, including explicit failure status where applicable. Include model version, run ID, and seed.

**Done when:** every model's forecast coverage reconciles with the common table, probabilities are finite and in `[0, 1]`, and simulation never reads future observed quotes.

### Step 7: Evaluate and write the results

**Implement:** the evaluation modules and script `08`.

1. Use validation days to select hyperparameters and finalize the pipeline. Freeze settings before the final test run.
2. Score the same eligible forecast rows using Brier score and log loss. Record any numerical probability clipping; plot calibration curves with bin counts.
3. Report results overall, by instrument, by relative tick-size group, by liquidity regime, and near the predefined regime transitions. Include day counts, forecast counts, and coverage.
4. Report paired score differences between models. For uncertainty, resample whole trading days and recompute differences using the same sampled days for all models; preserve the cross-instrument observations within each sampled date.
5. State the aggregation rule, such as equal weight per instrument-day, and show whether conclusions change under forecast-weighted aggregation. A small number of test days limits the precision of subgroup conclusions.
6. Write the report around effect sizes, uncertainty, calibration, and data/model limitations, including when Hawkes does not improve prediction.

**Done when:** a saved run produces all report tables and figures, all models are compared on the same documented sample, and the report distinguishes validation choices from final test findings.

## 5. Shared data and model interfaces

Agree on these contracts before separate model implementations. The full types, null rules, and uniqueness constraints belong in `docs/data_dictionary.md`.

| Dataset | Required contents and convention |
| --- | --- |
| Raw inventory | `symbol`, `trading_date`, source/dataset, file path, checksum, coverage, original record count |
| Split manifest | Exactly one `split` per trading date; choose the number of sessions in each split later |
| Canonical events | Unique `event_id`, `logical_event_id`, source-record linkage, symbol/date, UTC event time, record order, raw action, canonical type, resting side, price, size, level/placement information, quality flags |
| Quotes | Symbol/date, completed-event ID/time, best bid/ask prices, best sizes, spread, mid-price, validity |
| Queues | Completed-event ID/time, side, price level, price, displayed size, order count; enough state to initialize the selected simulator |
| Features | `forecast_id`, as-of event ID/time, imbalance, spread, depth, past event-rate features, time-of-day, tick group, liquidity regime, transition flag |
| Forecasts | Unique `forecast_id`, symbol/date, time, split, `y_up`, next-move time, censoring reason, common eligibility flag |
| Predictions | Unique `(run_id, model, forecast_id)`, `p_up`, status, simulation path count, unfinished-path count, seed |

Store timestamps in UTC with nanosecond precision; derive session boundaries and trading dates with `America/New_York` so daylight-saving changes are handled. Retain provider fixed-point price integers and scale metadata during reconstruction. Handle undefined-price sentinels explicitly. The source fields and units are described in the [MBO schema](https://databento.com/docs/schemas/mbo).

Models should expose equivalent operations, even if their internal implementations differ:

```python
fit(training_data, config) -> fitted_model
save(fitted_model, output_path) -> None
load(model_path) -> fitted_model
predict_up(forecast_rows, book_states, observed_history, config) -> prediction_table
```

Arrival models also need a consistent interface for generating their next event. The shared simulator owns book transitions. The logistic benchmark directly generates probabilities and does not use queue simulation.

For every run, save the resolved configurations, data-manifest checksum, code revision when available, dependency versions, fitting diagnostics, and random seeds under `artifacts/<run_id>/`.

## 6. Environment and planned execution

The proposed stack is Python with NumPy/SciPy for numerical work, pandas or Polars with PyArrow for tabular data and Parquet, scikit-learn for logistic regression, Matplotlib for figures, PyYAML for configuration, and pytest for checks. Use the Databento SDK to read the source encoding where needed. Choose one primary table library and lock the working environment together.

From the repository root, use the existing uv project to install the locked dependencies and run the current checks:

```bash
uv sync --locked
PYTHONPATH=src uv run pytest -v
uv run python src/saf/config.py
PYTHONPATH=src uv run python -m saf.data.ingest --help
PYTHONPATH=src uv run python -m saf.data.replay --help
PYTHONPATH=src uv run python -m saf.features
PYTHONPATH=src uv run python -m saf.labels
PYTHONPATH=src uv run python -m saf.models.imbalance
PYTHONPATH=src uv run python -m saf.models.poisson
```

Pytest is included in the `dev` dependency group, which `uv sync` installs by default. `PYTHONPATH=src` makes the current source tree importable without installing the package. The feature, label, and model commands above run synthetic in-module examples. They do not train on downloaded market data or evaluate held-out performance. The standalone Poisson example uses manual counts; [the runnable code guide](docs/code_examples.md#9-runnable-synthetic-workflow) shows automatic time binning, state-conditioned counts, and Poisson fitting together.

To preview an already obtained local file:

```bash
PYTHONPATH=src uv run python -m saf.data.replay path/to/file.dbn.zst --limit 5
```

`--limit` counts completed raw-event groups (`ReplayStep` objects), not raw records or classified research events. A replacement group can contain two research events; a reset can contain none. A limited preview is not a full-file reconstruction validation.

Keep `.env.example` limited to variable names with empty values; real values stay in local environment variables or an ignored `.env`. Reading already obtained local files does not require an API key. Configure data locations consistently in `project.yaml`.

**Planned command contract:** implement these flags in the scripts. These examples will work only after the corresponding files have been created. Use the same run ID throughout a run. List `pilot_training_dates` and `pilot_validation_dates` in `project.yaml`, and validate them against the full split manifest.

```bash
uv run python scripts/01_prepare_data.py --config configs/project.yaml
uv run python scripts/02_reconstruct_books.py --config configs/project.yaml --pilot
uv run python scripts/03_build_features.py --config configs/project.yaml --eval configs/evaluation.yaml --pilot
uv run python scripts/04_fit_tails.py --config configs/project.yaml --models configs/models.yaml --pilot --run-id pilot_001
uv run python scripts/05_fit_baselines.py --config configs/project.yaml --models configs/models.yaml --pilot --run-id pilot_001
uv run python scripts/06_fit_hawkes.py --config configs/project.yaml --models configs/models.yaml --pilot --run-id pilot_001
uv run python scripts/07_predict.py --config configs/project.yaml --eval configs/evaluation.yaml --split validation --pilot --run-id pilot_001
uv run python scripts/08_evaluate.py --config configs/project.yaml --eval configs/evaluation.yaml --split validation --pilot --run-id pilot_001
```

Define `--pilot` as processing the listed training and validation subsets, fitting on the training subset only, and producing validation forecasts on the validation subset only. To scale up, rerun data preparation and processing without `--pilot`, then fit and validate under a new run ID. After freezing the selected configuration, run prediction and evaluation with `--split test` using the saved fitted models. Changing the split must not trigger refitting.

For data access, inventory the team's existing raw files, record the Databento delivery format and access arrangements, and implement ingestion for that format before adding an optional downloader.

## 7. Schedule and deliverables

The proposal sets a **December 1 checkpoint**. The internal dates below are the original suggested targets, not claims that those deliverables are complete. See the implementation progress section for actual status. The final submission deadline still needs to be recorded.

| Target | Deliverable | Evidence |
| --- | --- | --- |
| November 19-21 | Configuration, schema, sample inventory, one instrument-day replay | Frozen initial decisions, fixture tests, first quality summary |
| November 22-24 | Validated processing pipeline and initial Parquet outputs | Reconstruction checks and common pilot features/labels |
| November 25-27 | Initial tail comparisons, baseline rates, shared simulator | Reproducible tables and pilot simulated forecasts |
| November 28-30 | Pilot Hawkes fits and integrated validation run | Convergence/residual diagnostics and comparable model outputs |
| December 1 | Checkpoint package matching the proposal | Validated books, Parquet files, initial cross-instrument tails, Poisson/queue-reactive simulator, pilot Hawkes models |
| After checkpoint | Complete full-sample fitting, finalize validation choices, run held-out test | Frozen configuration and reproducible comparison tables |
| Before final submission | Final report and presentation | Reviewed figures, methods, uncertainty, limitations, reproduction instructions |

The pilot is an early integration milestone. The December 1 report should state actual instrument/day coverage and clearly identify any incomplete proposal deliverables.

## 8. Collaboration and acceptance checklist

Anyone with availability can pick up the next task whose prerequisites are ready. Let the group know when starting a task to avoid duplicate work, and share progress and outputs so another teammate can continue it when needed.

Use one branch per component, for example `feature/book-reconstruction` or `feature/hawkes`. Keep changes small enough to review. Each handoff should include the affected interface, an example input/output, verification evidence, and any data or configuration change. Record methodological decisions in `docs/decisions.md` and experimental outcomes in `docs/experiment_log.md`.

Keep secrets, `.venv/`, raw market data, large Parquet files, and generated run directories out of Git. Commit code, configuration templates, documentation, and synthetic fixtures. Keep report figures accessible through the agreed shared storage or selected small report assets.

Before the final comparison:

- [x] The chosen trading calendar and chronological split are fixed for the experiment and reproducible.
- [ ] Stock selection, regime thresholds, feature scaling, state bins, and shared mark distributions use training information only.
- [ ] Execution-related records cannot reduce a queue or count an execution twice.
- [ ] Prices, timestamps, sessions, event boundaries, and source ordering are documented.
- [ ] Tail comparisons include alternative distributions, support choices, and sample counts.
- [x] Poisson and queue-reactive rates use valid time exposure.
- [ ] Hawkes decay choices use validation data; convergence, stability, and time-rescaling checks are saved.
- [x] All arrival models use the same queue-transition and simulation stopping rules.
- [ ] Every forecast uses only observed history, and censoring/failure coverage is reported.
- [x] Scores use common forecast rows and paired day-block uncertainty intervals.
- [ ] Test findings are generated after the configuration is frozen.
- [ ] Another teammate can reproduce the tables and figures from the saved run record.

Open choices to settle at the first team meeting: sample size, exact dates, chronological split, and stock candidate universe; data delivery/access; eligible event levels and modification mapping; liquidity-regime and transition definitions; forecast frequency; simulation budget and unfinished-path policy; and final submission date.

## 9. Reading list

The following papers are listed in the proposal. Document the specific definitions and assumptions adopted from the reading when implementing each component.

- Zovko, I., and Farmer, J. D. (2002). *The power of patience: A behavioural regularity in limit-order placement.* Quantitative Finance, 2(5), 387-392. [DOI](https://doi.org/10.1088/1469-7688/2/5/308). Relevant to placement-distance tails.
- Cont, R., Stoikov, S., and Talreja, R. (2010). *A stochastic model for order book dynamics.* Operations Research, 58(3), 549-563. [DOI](https://doi.org/10.1287/opre.1090.0780). Relevant to the Poisson queueing baseline.
- Huang, W., Lehalle, C.-A., and Rosenbaum, M. (2015). *Simulating and analyzing order book data: The queue-reactive model.* Journal of the American Statistical Association, 110(509), 107-122. [Preprint](https://arxiv.org/abs/1312.0563). Relevant to state-dependent intensities and queue simulation.
- Bacry, E., Mastromatteo, I., and Muzy, J.-F. (2015). *Hawkes processes in finance.* Market Microstructure and Liquidity, 1(1), 1550005. [Preprint](https://arxiv.org/abs/1502.04592). Relevant to multivariate excitation, fitting, and diagnostics.
