# Standalone commands and verification

Last updated: 2026-12-11. For the final paper, start with `REPRODUCE.md` and the last section of this file. Sections for earlier milestones refer to milestone manuscripts and report builders that are kept in the working project but left out of the final code archive.

Run from the project root with Python 3.12 and uv. No other project is required.

```sh
uv sync --locked
uv run pytest -q
uv run python scripts/download_data.py
uv run python scripts/run_checkpoint.py
uv run python scripts/run_checkpoint.py --output-dir outputs/reproduction
./scripts/check.sh
```

Network access is required for initial dependencies and public-source downloads. If GitHub cannot be resolved from the current shell, run acquisition from a network-enabled shell; later processing needs no network. Imported project caches are not supported. The source manifest must record direct `public_download` acquisition; legacy manifests are rejected even when their file hashes match.

`data/raw/source_manifest.json` records URLs, actual retrieval times, source-payload hashes, and the filtered local-table hashes. Later runs verify this project's own downloaded files. The original historical publication time remains unknown: a new download does not establish historical pregame publication vintage.

## Outputs after a successful run

- `data/processed/player_features.parquet`: participation rows and features, including unknown outcomes.
- `outputs/checkpoint/source_manifest.json`: this project's acquisition record.
- `data_audit.csv`, `missingness.csv`, `unmapped_participation.csv`, `ambiguous_ids.csv`, `unmatched_schedule.csv`, `weekly_stats_without_snap_match.csv`: data coverage and exclusions.
- `scoring_audit.csv`, `scoring_examples.csv`, `alignment_audit.json`, `feature_audit.csv`: scoring/timing evidence.
- `predictions.csv`, `metrics.csv`, `ridge_tuning.csv`: actual 2023 model-selection results on identical eligible cases.
- `weekly_metrics.csv`, `weekly_mae.png`, `team_game_metrics.csv`, `team_game_summary.csv`: diagnostics and descriptive grouped errors.
- `run_summary.json`: environment, fit schedule, feature example, and sample counts.

`./scripts/check.sh` runs all tests and independent exported-MAE arithmetic, verifies source hashes and direct-download provenance, and compares primary/reproduction artifacts. Both pipeline runs must succeed first. It must not report success based on archived results.

## Report and packaging

After both pipeline runs and `./scripts/check.sh` succeed, regenerate the draft from current artifacts. Review and edit `milestones/02_baseline_checkpoint.md` before exporting:

```sh
uv run python scripts/check_examples.py
uv run python scripts/write_checkpoint_report.py
uv run python scripts/export_report.py
uv run python scripts/package_checkpoint.py
```

PDF export requires installed Pandoc, XeLaTeX, and Poppler. Inspect all rendered page PNGs in `tmp/pdfs/`. The ZIP includes allowlisted project code/docs/evidence and excludes raw data, environments, archives, and private app files. Neither command should release superseded or unverified results.

## Worked examples

`uv run python scripts/check_examples.py` verifies the McCaffrey forecast and Peterson scoring example directly from the raw tables, without calling the model feature/scoring helpers. Details and official-source links are in `docs/verification_examples.md`; machine-readable evidence is in `outputs/spot_checks/`. These artifacts are separate from the model-run reproduction outputs.

## November 16 early paper draft

The editable manuscript is `milestones/03_early_paper_draft.md`. Export it with:

```sh
.venv/bin/python scripts/export_early_draft.py
```

This requires the same Pandoc, XeLaTeX, and Poppler tools as the checkpoint export, plus the installed Times New Roman font. The output is `output/pdf/Liu_Allen_Early_Draft.pdf`; QA page images are in `tmp/pdfs/early_draft/`. The header in `paper/early_draft_header.tex` supplies a compact NeurIPS-style draft layout. The course-provided template is not present locally; replace this header with the required template for the final paper. The early-draft exporter preserves checkpoint deliverables and does not train models or evaluate reserved seasons.

## November 30 Analysis Complete

From the project root with the locked Python environment:

```sh
uv sync --locked
uv run python scripts/download_data.py
uv run python scripts/run_checkpoint.py
uv run python scripts/run_analysis.py
uv run python scripts/run_analysis.py --final-test
```

The first analysis command writes the development audits, sampled source evidence, coverage, tuning results, paired intervals, common-case predictions and a freeze record to `outputs/analysis_complete/`. The second checks that the rerun matches the freeze, downloads the public 2024–2025 tables into `data/analysis_test_raw/`, verifies the sources and scores both years with the 2018–2022 fits. A network-enabled shell is required for first acquisition. If interrupted before a test-source manifest is created, rerun the command to acquire and verify the full set.

For a fresh acquisition from the standalone ZIP, use `--output-dir outputs/analysis_rebuilt` for **both** analysis commands. Source releases can be revised, and a fresh retrieval has a different acquisition timestamp. The bundled manifest and freeze record identify the original analysis. The validation run compares its shared predictions and keys with the baseline checkpoint in `outputs/checkpoint/`. Use `--reference-dir` to point to a rebuilt checkpoint if it was written elsewhere.

After updating the milestone manuscript with any new test results, run `.venv/bin/python scripts/export_analysis.py` to verify the reported MAEs and tables, render page PNGs in `tmp/pdfs/analysis_complete/`, and refresh both submission files.

## December 4 paper and video draft

The December 4 draft was built from the source now named `paper/final_paper.tex` with `scripts/export_final_paper.py`. See the next section.

## December 11 final submission

Last updated: 2026-12-11. The final paper source is `paper/final_paper.tex`, built by `scripts/export_final_paper.py`. Order matters: package first, then export, because the exporter embeds the archive and refuses one whose paper source, exporter, or `REPRODUCE.md` is out of date.

```sh
.venv/bin/python scripts/package_final.py
.venv/bin/python scripts/export_final_paper.py --review
.venv/bin/python scripts/export_final_paper.py --video-url 'https://host/final-video' [--code-url 'https://host/code.zip']
pdfinfo -f 1 -l 1 -url output/pdf/Liu_Allen_FinalPaper.pdf
pdfdetach -list output/pdf/Liu_Allen_FinalPaper.pdf
```

- `package_final.py` excludes the earlier-milestone report builders. It checks the seven `code_sha256` entries in `outputs/analysis_complete/freeze.json` against the current files, then writes `output/Liu_Allen_FinalCode.zip`. The archive holds code, tests, docs, the paper source, frozen outputs, manifests, the freeze record and `REPRODUCE.md`, but no raw data or environments.
- The exporter rebuilds the tables and figure from the frozen CSVs. It recomputes 17 numbers quoted in the abstract, scope box and results and fails if any is missing from the PDF text. It attaches the code archive with Poppler `pdfattach` and checks that the extracted attachment matches byte for byte. It also checks the page-one video link and the optional code link.
- Review mode writes `output/pdf/Liu_Allen_FinalReview.pdf`. Video mode writes `output/pdf/Liu_Allen_FinalPaper.pdf`, the version with the page-one video link.
- Recording materials: `output/video/Liu_Allen_FinalSlides.pptx` and `output/video/Liu_Allen_FinalRecordingScript.md`. The preliminary versions are kept for the record.
