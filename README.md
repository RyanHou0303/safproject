# Order Flow and Price Prediction across Liquidity Regimes on Nasdaq

This project asks whether modelling how order arrivals cluster helps predict the **direction of the next mid-price move**, beyond intraday seasonality and queue imbalance, and whether that varies with relative tick size and liquidity. We reconstruct Nasdaq order books from Databento MBO data, fit three arrival models (Poisson time of day, queue-reactive, multivariate Hawkes), turn each into next-move forecasts with one shared queue simulator, and compare them with a queue-imbalance logistic benchmark on held-out days.

Further documentation lives in [`docs/`](#documentation).

## Status report (December 1, 2026)

**Done.**

- Replay of Nasdaq MBO data into order books, six-stream event classification, and per-day processing with cross-checks (`scripts/process_days.py`). SPY: 30 days processed, 100% valid-quote coverage, every cross-check passes.
- All three arrival models and the logistic benchmark fitted on 20 SPY training days and scored on 5 validation days. The 20/5/5 chronological split is confirmed; the 5 test days stay unloaded until model choices are frozen.
- A shared best-queue simulator turns each arrival model into next-move forecasts, scored against the benchmark on the same 20,000 validation points.
- 121 passing synthetic tests.
- Report scaffolding: a 3-page progress draft and the full paper in NeurIPS format (`reports/`).

**NVDA processed.** NVDA raw data for the same 30 sessions arrived on 2026-12-01; all 30 days are processed into `data/processed/nvda_30d/` with every cross-check passing (100% valid-quote coverage). The analysis has not been run on NVDA yet.

**Headline results (SPY validation days).** Arrival models, log-likelihood gain per second over a constant rate:

| Poisson time of day | Queue-reactive | Queue-reactive × time of day | Hawkes |
|---:|---:|---:|---:|
| 16.6 | 22.9 | 39.3 | 471.9 |

Next-move forecasts:

| Forecast | Log loss | AUC | Gain vs. imbalance (nats) | 95% CI, resampling days |
|---|---:|---:|---:|:---:|
| Logistic: imbalance (benchmark) | 0.6823 | 0.587 | — | — |
| Simulated: Hawkes | 0.6847 | 0.585 | −0.0024 | [−0.0041, −0.0007] |
| Simulated: Poisson time of day | 0.6885 | 0.584 | −0.0061 | [−0.0085, −0.0038] |
| Simulated: queue-reactive × time of day | 0.7273 | 0.585 | −0.0450 | [−0.0511, −0.0386] |

Hawkes fits order arrivals far better than the other models, but no simulated forecast yet beats the imbalance benchmark. All forecasts rank points equally well; the gap is calibration. A diagnosis (2026-12-01) traced it to clustered same-side cancellations, such as a quote being withdrawn in several steps. Models whose rates depend only on the current book cannot produce these runs, so the imbalance they start from fades too slowly. This is evidence for the project's hypothesis rather than a simulator bug. Full tables, findings, and the diagnosis: [docs/results_spy_30d.md](docs/results_spy_30d.md).

**Decisions needed (team).**

1. Placement clusters: model them as point masses on a smooth background, exclude them, or restrict the tail study to 1–30 ticks.
2. Queue-reactive buckets: 8 per side is recommended (the notebook fit ends up with 7). Also decide whether replacement legs and multi-level sweeps belong in the best-quote streams.
3. Hawkes decay set for simulation (the "3 fast" set loses under 0.2% of the likelihood with half the parameters), and whether to enforce stability, since fits are near-critical.

**Next steps, in order.**

1. **Model the clustering that the simulators miss:** a Hawkes model whose baseline depends on queue state, or order-level queues where a withdrawal removes whole orders. A quick recalibration check on validation days will show how much is lost purely to calibration.
2. **Other refinements:** a day-level intensity scale (activity varies about 8× across days), size marks for executions, and a nonlinear imbalance term for the benchmark.
3. **More instruments:** run the analysis on NVDA (processed), then add QQQ; fit jointly by adding symbols to `HAWKES_SYMBOLS` in the notebook.
4. **Pipeline hygiene:** move the slow Hawkes fits into a cached script; validate one reconstructed day against provider best quotes.
5. **Final test run:** freeze all choices, then score the five test days (November 20–27) once.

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
```

Each day takes 3–55 minutes and about 200 MB of memory. Output goes to `data/processed/<symbol>_30d/<SYMBOL>_<date>/` (one folder per symbol); the sessions file defaults to the symbol's manifest. A day fails unless state exposure, logged events, and pipeline counts agree.

**Analysis.** Run `notebooks/01_spy_30d_analysis.ipynb` top to bottom (about 80 minutes and 7 GB peak memory, mostly the all-level Hawkes fit). Tables, figures, fitted models, and forecasts go to `artifacts/spy_30d/`.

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
│   ├── spy_30d.csv               # 30 trading dates and their train/validation/test split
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
│   └── simulation/next_move.py
├── scripts/
│   ├── process_days.py           # Main pipeline: replay days in parallel, write per-day inputs, cross-check
│   ├── replay_poisson_day.py     # One-day replay, Poisson rates, share flows, diagnostic plots
│   ├── placement_distance.py     # Where new orders are placed relative to the best (plots only)
│   ├── fit_placement_tails.py    # Discrete power-law tail fits for placement distances
│   ├── audit_placement.py        # Cross-checks placement references against an order-ID ledger
│   └── check_secrets.py          # Pre-commit credential scan
├── notebooks/
│   └── 01_spy_30d_analysis.ipynb # End-to-end analysis: data, placement, logistic, Poisson,
│                                 # queue-reactive, Hawkes, simulated forecasts, evaluation
├── tests/                        # 121 synthetic tests, one file per component (test_<component>.py)
├── artifacts/spy_30d/            # Generated (not tracked): tables/, figures/, hawkes_*.json, forecasts
├── docs/
│   ├── code_examples.md          # Key classes with a runnable synthetic example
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

## Documentation

- [Results: SPY 30 days](docs/results_spy_30d.md): full tables, findings, and the calibration diagnosis.
- [Code guide](docs/code_examples.md): key classes with a runnable synthetic example.
- [Implementation details](docs/implementation.md): per-component behaviour, test coverage, event-stream contract, raw data format, workflow diagram.
- [One-day diagnostics](docs/one_day_diagnostics.md): the first SPY replay, with Poisson and placement-tail figures.
- [Project plan](docs/project_plan.md): proposal scope, stages and completion criteria, interfaces, collaboration checklist, reading list.
