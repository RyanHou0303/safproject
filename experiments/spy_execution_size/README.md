# SPY trade size and new limit orders

This experiment extends Hubert's eight-stream [Hawkes baseline](../../src/saf/models/hawkes.py). A bid-side or ask-side execution can have a different effect on subsequent arrivals depending on its size. The cutoff is the median execution size on each side over the 20 training days (40 shares for both sides). Both fits are then scored on the same five validation days. The main comparison combines new orders joining or improving the best bid or ask. [Method and daily validation results](../../docs/results/spy_execution_size/README.md)

## Reproduce the validation comparison

From the repository root, use the project's Python environment, a C++17 compiler available as `c++`, and the `zstd` command. The input is the group's unpacked SPY MBO package containing `data/` and `checksums.csv`. Set `SPY_PACKAGE` to its directory. These commands write intermediates and scores under `runs/spy_execution_size/`.

```sh
uv sync --locked --group report
export SPY_PACKAGE=/path/to/SPY_MBO_20261016_20261127
SCRIPTS=experiments/spy_execution_size
RUN=runs/spy_execution_size
uv run python "$SCRIPTS/extract_days.py" --package "$SPY_PACKAGE" --output "$RUN/events"
uv run python "$SCRIPTS/fit_train.py" --events "$RUN/events" --output "$RUN"
uv run python "$SCRIPTS/score_validation.py" --directory "$RUN"
```

The extractor replays the dates labeled `train` and `validation` in the [team split](../../configs/spy_30d.csv). Fitting writes both models and their size cutoffs to `fit_parameters.npz`. Scoring writes `validation_daily.csv` and `validation_by_target.csv` and checks both models against the team's scoring routine. To reproduce the reported gain per 1,000 new orders, calculate `1000 * sum(add_gain_nats) / sum(add_events)` from the daily table. To check the scorer without the data package, run `uv run python experiments/spy_execution_size/score_validation.py --fixture-only`.
