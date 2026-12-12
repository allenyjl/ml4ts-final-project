---
created: 2026-12-10
updated: 2026-12-11
---

# Reproducing the final paper

Purpose: the commands that check and rebuild the results in *Next-Week NFL Fantasy Forecasting with Player and Team History* (ESE 4380 final paper). Run them from the root of `Liu_Allen_FinalCode.zip` after unzipping. Use Python 3.12 and [uv](https://docs.astral.sh/uv/).

## What is frozen

- `outputs/analysis_complete/freeze.json` is the freeze record. It fixes the training years (2018–2022), the validation year (2023), the test years (2024–2025), the ridge penalty grid, the selected penalties (all 0.1), the feature groups, and code hashes. It was written before the 2024–2025 data were downloaded.
- `outputs/checkpoint/source_manifest.json` and `outputs/analysis_complete/test_source_manifest.json` record source URLs, retrieval times, and file hashes for the development and test downloads.
- `outputs/analysis_complete/{validation,test}_predictions.csv` and `*_metrics.csv` hold the exact predictions and MAEs reported in the paper. Every model is scored on the same player-week keys.

Raw downloads are not included. Each source is public and listed in the manifests.

## 1. Check the saved results (no network after setup)

```sh
uv sync --locked
uv run pytest -q
uv run python scripts/package_final.py
uv run python scripts/export_final_paper.py --review
```

`package_final.py` confirms that the pipeline code and lockfile still match the hashes in the freeze record, then rebuilds the code archive, which the exporter attaches to the PDF. The exporter rebuilds every paper table and the figure from the frozen CSVs. It recomputes the abstract and results numbers and confirms each one appears in the rendered PDF. It writes `output/pdf/Liu_Allen_FinalReview.pdf`. A LaTeX install with XeLaTeX, Times New Roman, and Poppler (`pdfinfo`, `pdftotext`, `pdftoppm`, `pdfattach`, `pdfdetach`) is required.

## 2. Rebuild from fresh public downloads (network required)

```sh
uv run python scripts/download_data.py
uv run python scripts/run_checkpoint.py
uv run python scripts/run_analysis.py --output-dir outputs/analysis_rebuilt
uv run python scripts/run_analysis.py --output-dir outputs/analysis_rebuilt --final-test
```

The first analysis command reruns development and checks the configuration against the freeze record. The `--final-test` command downloads 2024–2025, verifies them, and scores them with the frozen 2018–2022 fits. Public sources can be revised after the original retrieval. A fresh download can therefore differ slightly from the saved manifests and predictions.

## Scope reminder

All forecasts condition on the player playing in the target week and on known PPR scores for the three most recent same-season games. The models do not forecast availability. Tight-end coverage is especially limited: 37.5% of 2023 TE appearances qualify.

More detail: `docs/commands.md` (all commands) and `docs/methodology.md` (definitions and leakage rules).
