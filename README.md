# Next-week NFL fantasy forecasting with player and team history

Last updated: 2026-12-11. ESE 4380 individual final project (Allen Liu).

**Question.** Do recent team passing and team sack rate reduce next-week PPR fantasy-point forecast error for running backs, wide receivers and tight ends, beyond the player's own recent statistics?

**Answer on the frozen 2024–2025 holdout (6,424 common player-weeks).** Player-history ridge lowers MAE from 4.9770 (three-game average) to 4.8422, a gain of 0.1348 PPR points. Adding team passing lowers it by a further 0.0033, a descriptive gain. Sack rate adds nothing.

**Scope.** All forecasts condition on the player playing in the target week and on known PPR scores for the three most recent same-season games. The models do not forecast availability. Only 37.5% of assembled 2023 tight end appearances qualify.

## Reproduce

See [REPRODUCE.md](REPRODUCE.md). In short, with Python 3.12 and uv:

```sh
uv sync --locked
uv run pytest -q
uv run python scripts/package_final.py
uv run python scripts/export_final_paper.py --review
```

## Layout

| Path | Contents |
| :--- | :--- |
| `paper/final_paper.tex` | Final paper source. Tables and the figure are generated from frozen CSVs at build time. |
| `scripts/` | Entry points: `download_data.py`, `run_checkpoint.py` (2018–2023 pipeline), `run_analysis.py` (ablations, freeze, `--final-test` holdout), `package_final.py`, `export_final_paper.py`, `check_examples.py`, `verify_checkpoint.py` and `check.sh`. |
| `src/checkpoint/` | Pipeline: `sources.py` (download and hash checks), `data.py` (participation universe, PPR scoring, unknown outcomes), `features.py` (lagged features), `evaluate.py` (models and metrics), `analysis.py` (ablations, coverage, intervals). |
| `tests/` | Temporal-alignment, leakage and analysis tests. |
| `outputs/analysis_complete/` | Frozen results: `freeze.json`, validation and test predictions and metrics, tuning, coverage, paired intervals, source-mismatch sample, the test source manifest, and data audits for both periods. |
| `outputs/checkpoint/` | Development source manifest and baseline-checkpoint predictions, which the validation rerun is compared against. |
| `docs/` | `methodology.md` (definitions and leakage rules), `commands.md` (all commands), `verification_examples.md` (worked scoring and timing checks). |
| `PROJECT PROPOSAL.md` | Submitted proposal. |

## Data rules

Sources are public nflverse player statistics, PFR snap counts distributed by nflverse, nflverse schedules and the DynastyProcess ID crosswalk. Raw downloads are not included; the manifests list URLs and hashes. A missing weekly-statistics record is treated as unknown, never zero. Training uses 2018–2022, validation uses 2023, and 2024–2025 was downloaded and scored only after the configuration was frozen.
