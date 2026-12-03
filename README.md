# Order Flow and Price Prediction across Liquidity Regimes on Nasdaq

This project asks whether modelling how order arrivals cluster helps predict the **direction of the next mid-price move**, beyond intraday seasonality and queue imbalance, and whether that varies with relative tick size and liquidity. The study compares three Nasdaq instruments that span the tick-size range: SPY (small relative tick), NVDA (middle) and KO (large). We reconstruct Nasdaq order books from Databento MBO data, fit three arrival models (Poisson time of day, queue-reactive, multivariate Hawkes), turn each into next-move forecasts with one shared queue simulator, and compare them with a queue-imbalance logistic benchmark on held-out days.

Further documentation lives in [`docs/`](#documentation).

## Status report (December 1, 2026)

**Done.**

- Replay of Nasdaq MBO data into order books, six-stream event classification, and per-day processing with cross-checks (`scripts/process_days.py`). **SPY, NVDA and KO: 30 days each processed**, 100% valid-quote coverage, every cross-check passes.
- All three arrival models and the logistic benchmark fitted on 20 training days and scored on 5 validation days, **for each of SPY, NVDA and KO** (notebooks `01`–`03`), and compared across the three in `04_cross_asset_comparison.ipynb`. The 20/5/5 chronological split is confirmed; the 5 test days stay unloaded until model choices are frozen.
- A shared best-queue simulator turns each arrival model into next-move forecasts, scored against the benchmark on the same 20,000 validation points per symbol.
- 121 passing synthetic tests.
- Report scaffolding: a 3-page progress draft and the full paper in NeurIPS format (`reports/`).

**Three instruments across the tick-size range** (Nasdaq-only book, training and validation days):

| | SPY | NVDA | KO |
|---|---:|---:|---:|
| Mean price | $756 | $193 | $95 |
| Relative tick | 0.13 bp | 0.52 bp | 1.05 bp |
| Time at a 1-tick spread | 17% | 30% | 71% |
| Events per day (median) | 18.2M | 10.9M | 0.63M |

**Headline results (validation days).** Arrival models, Hawkes log-likelihood gain over a constant rate, and next-move forecasts as log-loss gain against the queue-imbalance benchmark (95% interval from resampling 15-minute blocks; primary test = Hawkes vs. benchmark, HAC test, Holm across symbols):

| | SPY | NVDA | KO |
|---|---:|---:|---:|
| Hawkes gain per best-quote event (nats) | 2.0 | 2.3 | 3.5 |
| Imbalance benchmark vs. base rate (log loss) | 1.6% better | 1.6% better | 3.2% better |
| Simulated Hawkes vs. benchmark | −0.0024 [−0.0038, −0.0007] | +0.0009 [−0.0009, +0.0027] | −0.0040 [−0.0070, −0.0010] |
| Primary test (Holm p) | 0.010, worse | 0.35, no difference | 0.029, worse |
| Simulated Poisson vs. benchmark | −0.0061 | −0.0064 | −0.0131 |
| Simulated queue-reactive vs. benchmark | −0.0450 | −0.0152 | −0.0234 |

- **Clustering explains arrivals for every symbol**, and more per event as the tick grows. Hawkes is far ahead of time-of-day and queue-reactive rates everywhere.
- **No simulated forecast clearly beats queue imbalance.** Hawkes is the best simulated model on every symbol: a statistical tie for NVDA, a narrow loss for SPY and KO. The losses are calibration, not ranking; simulated forecasts rank points as well as the benchmark.
- **Cross-asset excitation is small.** A joint Hawkes model beats each instrument's own model on validation likelihood (by 1.4–4.8% of the own model's gain), mostly through sub-millisecond co-movement of SPY and NVDA quotes, with SPY leading.
- **The spread state matters more than the symbol.** Every simulator loses at a 1-tick spread on every symbol. At 2 ticks, Hawkes and Poisson beat the benchmark for NVDA and KO. KO spends 71% of its time at 1 tick and loses overall; NVDA, mostly at 2 ticks, ties. SPY is the exception: Hawkes loses narrowly at every spread. The SPY diagnosis (2026-12-01) traced the 1-tick weakness to clustered same-side cancellations, such as a quote withdrawn in several steps, which models driven only by the current book cannot produce.

Full tables: [docs/results_cross_asset_30d.md](docs/results_cross_asset_30d.md) (three-asset comparison) and [docs/results_spy_30d.md](docs/results_spy_30d.md) (SPY detail and the calibration diagnosis).

**Decisions needed (team).**

1. Placement clusters: model them as point masses on a smooth background, exclude them, or restrict the tail study to 1–30 ticks.
2. Queue-reactive buckets: 8 per side is recommended (the notebook fit ends up with 7). Also decide whether replacement legs and multi-level sweeps belong in the best-quote streams.
3. Hawkes decay set for simulation (the "3 fast" set loses under 0.2% of the likelihood with half the parameters), and whether to enforce stability, since fits are near-critical.

**Next steps, in order.**

1. **Model the clustering that the simulators miss, aimed at the 1-tick regime:** a Hawkes model whose baseline depends on queue state, or order-level queues where a withdrawal removes whole orders. A quick recalibration check on validation days will show how much is lost purely to calibration.
2. **Other refinements:** a day-level intensity scale (activity varies about 8× across days), size marks for executions, and a nonlinear imbalance term for the benchmark.
3. **Cross-asset follow-up:** the joint Hawkes fit (done) finds small cross-instrument excitation, mostly SPY leading NVDA at sub-millisecond scales. Test whether SPY's recent events improve NVDA's next-move forecasts. Keep shared settings identical across the per-symbol notebooks.
4. **Pipeline hygiene:** move the slow Hawkes fits into a cached script; validate one reconstructed day against provider best quotes.
5. **Final test run:** run section 10 (Freeze) of `01`–`03`, which writes `notebooks/test_configs/`, then run `05_test_results.ipynb` once (scaffolded, not run) to score the five test days (November 20–27) for all three symbols.

## Schedule

The proposal sets a **December 1 checkpoint**. The internal dates are the original targets; the status report above records what is actually done. The final submission deadline still needs to be recorded.

| Target | Deliverable | Evidence |
| --- | --- | --- |
| November 19–21 | Configuration, schema, sample inventory, one instrument-day replay | Frozen initial decisions, fixture tests, first quality summary |
| November 22–24 | Validated processing pipeline and initial Parquet outputs | Reconstruction checks and common pilot features/labels |
| November 25–27 | Initial tail comparisons, baseline rates, shared simulator | Reproducible tables and pilot simulated forecasts |
| November 28–30 | Pilot Hawkes fits and integrated validation run | Convergence/residual diagnostics and comparable model outputs |
| December 1 | Checkpoint package matching the proposal | Validated books, Parquet files, initial cross-instrument tails, Poisson/queue-reactive simulator, pilot Hawkes models |
| After checkpoint | Full-sample fitting, final validation choices, held-out test | Frozen configuration and reproducible comparison tables |
| Before final submission | Final report and presentation | Reviewed figures, methods, uncertainty, limitations, reproduction instructions |

## Setup

**Environment.** Python with [uv](https://docs.astral.sh/uv/); dependencies are locked in `uv.lock`.

```bash
uv sync --locked                    # creates .venv with runtime and dev dependencies
PYTHONPATH=src uv run pytest -q     # synthetic tests; no market data needed
```

Commands use `PYTHONPATH=src` (or the scripts add `src/` themselves); the package is not installed. `git config core.hooksPath .githooks` enables the pre-commit check that rejects credentials.

**Raw data.** Databento `XNAS.ITCH` MBO files are not in Git. Place them as

```text
data/raw/XNAS.ITCH/<SYMBOL>/xnas-itch-YYYYMMDD.mbo.dbn.zst          # one UTC-dated file per day
data/metadata/databento/<SYMBOL>_MBO_20261016_20261127/sessions.csv  # trading dates, hours, early closes
```

Files are split by UTC day: files dated Saturday hold Friday's after-hours messages and are not needed. Check deliveries against their `checksums.csv`. Reading local files needs no API key.

**Process days** (replay each day once and write every input the notebook reads):

```bash
.venv/bin/python scripts/process_days.py --symbol SPY --all --jobs 6
.venv/bin/python scripts/process_days.py --symbol NVDA --all --jobs 10
.venv/bin/python scripts/process_days.py --symbol KO --all --jobs 10
```

A day takes about 1 minute (KO) to 35 minutes (the busiest SPY and NVDA days) and about 200–500 MB of memory. Output goes to `data/processed/<symbol>_30d/<SYMBOL>_<date>/` (one folder per symbol); the sessions file defaults to the symbol's manifest. A day fails unless state exposure, logged events, and pipeline counts agree.

**Analysis.** Run the per-symbol notebooks `01_spy_30d_analysis.ipynb`, `02_nvda_30d_analysis.ipynb` and `03_ko_30d_analysis.ipynb` top to bottom (about 20–40 minutes each when the machine stays awake, mostly the Hawkes fits; peak memory about 7 GB for SPY). Each writes tables, figures, fitted models and forecasts to `artifacts/<symbol>_30d/`. Then run `04_cross_asset_comparison.ipynb`, which reads those tables and writes to `artifacts/cross_asset_30d/`; its joint Hawkes fit across instruments adds about 10 minutes (`RUN_JOINT_HAWKES`). The per-symbol notebooks share every setting except the symbol, so a settings change must be made in all three.

**Reports.** `quarto render` from the repo root renders `reports/final_paper.ipynb` and `reports/draft.ipynb` to NeurIPS-style PDFs. It uses outputs saved in the notebooks; add `--execute` to rerun them. Quarto must use the project venv: activate `.venv`, or put `QUARTO_PYTHON=/absolute/path/to/.venv/bin/python` in a git-ignored `_environment.local`.

## Repository structure

```text
safproject/
├── README.md                     # Status, schedule, setup, structure (this file)
├── pyproject.toml, uv.lock       # Dependencies (uv)
├── _quarto.yml                   # Quarto project: renders reports/*.ipynb
├── .env.example                  # Variable names only; real values stay local
├── .githooks/pre-commit          # Runs scripts/check_secrets.py before each commit
├── configs/
│   ├── project.yaml              # Dataset, schema, symbols, session hours, paths, seed
│   ├── spy_30d.csv               # 30 trading dates and the train/validation/test split (shared by all symbols)
│   └── pilot_10d.csv             # Earlier 10-day pilot dates
├── data/                         # Only metadata is tracked; raw and processed data stay local
│   ├── metadata/databento/<SYMBOL>_MBO_.../   # Delivery README, sessions.csv, checksums, dataset.json
│   ├── raw/XNAS.ITCH/<SYMBOL>/                # Original .dbn.zst files, unchanged
│   └── processed/<symbol>_30d/<SYMBOL>_<date>/  # process_days.py outputs, one folder per symbol
├── src/saf/                      # Reusable library code (see below)
│   ├── config.py
│   ├── features.py, labels.py
│   ├── data/                     # ingest, book, events, replay, binning, state_events,
│   │                             # queue_state, event_log, day_grid
│   ├── models/                   # imbalance, poisson, queue_reactive, hawkes
│   ├── simulation/next_move.py
│   └── evaluation/inference.py
├── scripts/
│   ├── process_days.py           # Main pipeline: replay days in parallel, write per-day inputs, cross-check
│   ├── replay_poisson_day.py     # One-day replay, Poisson rates, share flows, diagnostic plots
│   ├── placement_distance.py     # Where new orders are placed relative to the best (plots only)
│   ├── fit_placement_tails.py    # Discrete power-law tail fits for placement distances
│   ├── audit_placement.py        # Cross-checks placement references against an order-ID ledger
│   └── check_secrets.py          # Pre-commit credential scan
├── notebooks/
│   ├── 01_spy_30d_analysis.ipynb      # End-to-end per-symbol analysis: data, placement, logistic, Poisson,
│   │                                  # queue-reactive, Hawkes, simulated forecasts, evaluation (run)
│   ├── 02_nvda_30d_analysis.ipynb     # Same sections for NVDA (run)
│   ├── 03_ko_30d_analysis.ipynb       # Same sections for KO (run)
│   ├── 04_cross_asset_comparison.ipynb  # Regimes, tails, benchmark, arrival models, forecasts vs. tick size,
│   │                                    # joint Hawkes across instruments (run)
│   ├── 05_test_results.ipynb      # One-time test-day scoring from the frozen configs, all symbols (scaffold)
│   └── test_configs/              # Frozen settings + Hawkes model per symbol, written by section 10 of 01-03
├── tests/                        # 125 synthetic tests, one file per component (test_<component>.py)
├── artifacts/<symbol>_30d/       # Generated per symbol (not tracked): tables/, figures/, hawkes_*.json, forecasts
├── artifacts/cross_asset_30d/    # Generated by the comparison notebook
├── docs/
│   ├── code_examples.md          # Key classes with a runnable synthetic example
│   ├── modeling_pipeline.md      # End-to-end modeling workflow and data-split usage
│   ├── results_cross_asset_30d.md  # SPY, NVDA and KO compared: benchmark, arrival models, forecasts by spread
│   ├── results_spy_30d.md        # Full 30-day results, findings, and the calibration diagnosis
│   ├── one_day_diagnostics.md    # First one-day replay: Poisson and placement-tail diagnostics
│   ├── implementation.md         # Per-component details, tests, data format, workflow diagram
│   ├── project_plan.md           # Proposal scope, planned stages, interfaces, checklist, reading list
│   └── figures/                  # Figures for the one-day diagnostics
└── reports/
    ├── final_paper.ipynb         # Full paper (Quarto → NeurIPS PDF)
    ├── draft.ipynb               # 3-page progress draft
    ├── draft_report.md           # Earlier markdown write-up of the results
    ├── references.bib
    ├── _neurips/, _macros*.*     # Title template, LaTeX header, math macros
    └── Styles/                   # NeurIPS 2025 style files
```

### Main libraries (`src/saf/`)

The data flows top to bottom: raw records → books and events → per-day inputs → fitted models → forecasts.

| Module | What it does |
| --- | --- |
| `config.py` | Loads `configs/project.yaml` and resolves paths. |
| `data/ingest.py` | Reads a local DBN file and yields MBO records in file order (`iter_mbo`). |
| `data/book.py` | Order book: resting orders by ID, displayed size per price level, best quote (`OrderBook`). |
| `data/events.py` | Turns one exchange message group into research events: add, execution, or cancel per side, with replacement legs marked (`classify_event`). |
| `data/replay.py` | Drives the books per data source and yields one `ReplayStep` per completed message group, with quotes before and after and the classified events. |
| `data/binning.py` | Counts events per stream in fixed time bins (default 15 minutes). |
| `data/state_events.py` | Counts events per time bin and exact best-queue sizes (small-sample prototype). |
| `data/queue_state.py` | Time spent in each queue state (spread × bid size × ask size) and the eight best-quote arrival counts; the input to queue-reactive rates. |
| `data/event_log.py` | Writes one Parquet row per event with timestamp, stream, size, and pre-event book state; loads it for Hawkes with one event per group and stream. |
| `data/day_grid.py` | One-second grid: the prevailing quote, the direction and delay of the next mid move, per-second best-quote counts, and placement distances. |
| `features.py` | Quote features: best sizes, spread, mid, queue imbalance. |
| `labels.py` | Next-mid-move labels (up/down/none) from a quote sequence. |
| `models/imbalance.py` | Logistic benchmark: P(up) from queue imbalance. |
| `models/poisson.py` | Poisson rates per time bin: event count ÷ valid exposure. |
| `models/queue_reactive.py` | Queue-reactive rates per state with sparse-state fallback, bucket selection, and held-out Poisson log-likelihood scoring. |
| `models/hawkes.py` | Multivariate Hawkes process (sum-of-exponentials kernels, time-of-day baseline, several instruments at once): fitting, held-out likelihood, residual diagnostics, simulation. |
| `simulation/next_move.py` | Shared best-queue simulator: runs any of the three arrival models from the observed book until the mid price moves, giving P(next move up); size draws, parallel forecasts. |
| `evaluation/inference.py` | Paired forecast comparisons on few days: mean gain with a 15-minute block-bootstrap interval and days won, a HAC (Diebold–Mariano-type) t-test for the primary comparison, Holm adjustment. |

## Documentation

- [Modeling pipeline](docs/modeling_pipeline.md): the whole workflow step by step, from raw messages to scored forecasts, and which days each step uses.
- [Results: three-asset comparison](docs/results_cross_asset_30d.md): SPY, NVDA and KO side by side, by spread regime.
- [Results: SPY 30 days](docs/results_spy_30d.md): full tables, findings, and the calibration diagnosis.
- [Code guide](docs/code_examples.md): key classes with a runnable synthetic example.
- [Implementation details](docs/implementation.md): per-component behaviour, test coverage, event-stream contract, raw data format, workflow diagram.
- [One-day diagnostics](docs/one_day_diagnostics.md): the first SPY replay, with Poisson and placement-tail figures.
- [Project plan](docs/project_plan.md): proposal scope, stages and completion criteria, interfaces, collaboration checklist, reading list.
