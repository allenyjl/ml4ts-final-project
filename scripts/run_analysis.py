#!/usr/bin/env python3
"""Run the Analysis Complete validation and locked final evaluation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.error import URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import pandas as pd

from checkpoint.analysis import (audit_mismatches, coverage, eligible, lagged_sack_rate,
                                 paired_intervals, sack_counts)
from checkpoint.data import build_dataset
from checkpoint.evaluate import ridge_model
from checkpoint.features import KEYS, QB_INPUTS
from checkpoint.sources import acquire

ROOT = Path(__file__).resolve().parents[1]
TRAIN = list(range(2018, 2023))
VALIDATION = 2023
TEST = [2024, 2025]
GRID = [.1, 1., 10., 100.]
GROUPS = {'ridge_player': [], 'ridge_player_qb': QB_INPUTS,
          'ridge_player_sack': ['sack_rate'], 'ridge_player_qb_sack': QB_INPUTS + ['sack_rate']}
COLUMNS = KEYS + ['position', 'game_id', 'team', 'fantasy_points_ppr']


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def load(raw, kind, seasons):
    return pd.concat([pd.read_parquet(raw / kind / f'{year}.parquet') for year in seasons], ignore_index=True)


def features(raw, seasons, audit_dir):
    audit_dir.mkdir(parents=True, exist_ok=True)
    rows = build_dataset(raw, seasons, audit_dir)
    regular = load(raw, 'player_stats', seasons).query("season_type == 'REG'").copy()
    games = sack_counts(regular.copy(), load(raw, 'schedules', seasons))
    games.sort_values(['season', 'week', 'team']).to_csv(audit_dir / 'sack_counts.csv', index=False)
    # This fixed fixture checks player-level counting against the published box score.
    if 2023 in seasons:
        check = games.loc[games.game_id.eq('2023_08_CIN_SF') & games.team.eq('SF')]
        if len(check) != 1 or tuple(check[['attempts', 'sacks_suffered']].iloc[0]) != (31, 2):
            raise ValueError('SF–CIN box-score sack count failed')
        sample = rows.loc[rows.player_name.eq('Christian McCaffrey') & rows.season.eq(2023) & rows.week.eq(10)]
        if len(sample) != 1:
            raise ValueError('Missing source timing check for McCaffrey')
        prior = games.loc[games.team.eq('SF') & games.season.eq(2023) & games.week.isin([6, 7, 8])]
        prior = prior.sort_values('week')
        if len(prior) != 3 or not prior.kickoff_utc.lt(sample.forecast_origin_utc.iloc[0]).all():
            raise ValueError('Worked sack-rate window violates forecast cutoff')
        totals = prior[['attempts', 'sacks_suffered']].sum()
        expected = totals.sacks_suffered / totals.sum()
        if not np.isclose(lagged_sack_rate(games, sample).iloc[0], expected):
            raise ValueError('Worked sack-rate window does not reproduce')
        write_json(audit_dir / 'sack_example.json', dict(
            games=prior.game_id.tolist(), attempts=int(totals.attempts), sacks=int(totals.sacks_suffered),
            rate=expected, origin=str(sample.forecast_origin_utc.iloc[0])))
    rows['sack_rate'] = lagged_sack_rate(games, rows)
    rows['position_feature'] = rows.input_position
    return rows, regular


def predictions(rows, models):
    result = rows[COLUMNS].copy()
    result['prediction_recent_average'] = rows.recent_ppr
    for name, model in models.items():
        result['prediction_' + name] = model.predict(rows)
    return result


def summarize(pred):
    records = []
    for season, subset in [('pooled', pred)] + list(pred.groupby('season')):
        if season == 'pooled' and pred.season.nunique() == 1:
            continue
        for position, group in [('ALL', subset)] + list(subset.groupby('position')):
            for column in pred.filter(like='prediction_'):
                loss = (group[column] - group.fantasy_points_ppr).abs()
                records.append(dict(season=season, position=position, model=column.removeprefix('prediction_'),
                                    n=len(group), mae=loss.mean()))
    return pd.DataFrame(records)


def write_results(pred, out, phase):
    pred.to_csv(out / (phase + '_predictions.csv'), index=False, float_format='%.15g')
    summarize(pred).to_csv(out / (phase + '_metrics.csv'), index=False, float_format='%.15g')


def run_validation(raw, reference_dir, out):
    acquire(raw, TRAIN + [VALIDATION])
    audit_dir = out / 'development_audits'
    rows, stats = features(raw, TRAIN + [VALIDATION], audit_dir)
    outside = pd.read_csv(audit_dir / 'weekly_stats_without_snap_match.csv')
    sample = audit_mismatches(rows, stats, load(raw, 'snap_counts', TRAIN + [VALIDATION]),
                              pd.read_parquet(raw / 'ff_playerids.parquet'), outside)
    sample.to_csv(out / 'source_sample.csv', index=False)
    sample.groupby(['direction', 'classification']).size().rename('sample_n').to_csv(out / 'source_sample_counts.csv')
    coverage(rows.loc[rows.season.eq(VALIDATION)]).to_csv(out / 'coverage.csv', index=False)
    cases = rows.loc[eligible(rows)]
    train = cases.loc[cases.season.isin(TRAIN)]
    val = cases.loc[cases.season.eq(VALIDATION)]
    models, selected, tuning = {}, {}, []
    for name, extras in GROUPS.items():
        candidates = []
        for alpha in GRID:
            model = ridge_model(extras, alpha).fit(train, train.fantasy_points_ppr)
            error = np.abs(model.predict(val) - val.fantasy_points_ppr).mean()
            tuning.append(dict(model=name, alpha=alpha, validation_mae=error, n=len(val)))
            candidates.append((error, alpha, model))
        _, selected[name], models[name] = min(candidates, key=lambda candidate: candidate[:2])
    pred = predictions(val, models)
    reference = pd.read_csv(reference_dir / 'predictions.csv')
    pd.testing.assert_frame_equal(pred[KEYS].reset_index(drop=True), reference[KEYS], check_dtype=False)
    np.testing.assert_allclose(pred[reference.filter(like='prediction_').columns],
                               reference.filter(like='prediction_'), atol=1e-9, rtol=0)
    comparisons = []
    for first, second in [('ridge_player', 'ridge_player_qb'), ('ridge_player', 'ridge_player_sack'),
                          ('ridge_player_qb', 'ridge_player_qb_sack')]:
        difference = (pred['prediction_' + first] - pred.fantasy_points_ppr).abs() - (
            pred['prediction_' + second] - pred.fantasy_points_ppr).abs()
        comparisons.append(paired_intervals(pred.assign(difference=difference)).assign(
            reference=first, candidate=second))
    pd.concat(comparisons).to_csv(out / 'validation_uncertainty.csv', index=False)
    pd.DataFrame(tuning).to_csv(out / 'validation_tuning.csv', index=False)
    write_results(pred, out, 'validation')
    freeze = dict(training=TRAIN, validation=VALIDATION, test=TEST, training_n=len(train), validation_n=len(val),
                  ridge_alphas=selected, grid=GRID, groups=GROUPS, seed=4380, repetitions=10_000,
                  fit='2018–2022 fit retained; no 2023 refit, no holdout tuning',
                  development_manifest_sha256=digest(raw / 'source_manifest.json'),
                  validation_predictions_sha256=digest(out / 'validation_predictions.csv'),
                  code_sha256={str(p.relative_to(ROOT)): digest(p) for p in sorted(
                      [*ROOT.glob('src/checkpoint/*.py'), ROOT / 'scripts/run_analysis.py', ROOT / 'uv.lock'])})
    return models, freeze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/analysis_complete'))
    parser.add_argument('--raw-dir', type=Path, default=Path('data/raw'))
    parser.add_argument('--reference-dir', type=Path, default=Path('outputs/checkpoint'))
    parser.add_argument('--test-raw-dir', type=Path, default=Path('data/analysis_test_raw'))
    parser.add_argument('--final-test', action='store_true', help='Evaluate the existing locked analysis on 2024–2025')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    freeze_path = out / 'freeze.json'
    if args.final_test and not freeze_path.is_file():
        parser.error('Generate and preserve the development freeze before loading test seasons')
    frozen = json.loads(freeze_path.read_text()) if freeze_path.exists() else None
    models, freeze = run_validation(args.raw_dir, args.reference_dir, out)
    if frozen is not None and frozen != freeze:
        raise SystemExit('The recorded development freeze differs from the current run. Preserve it in place.')
    if frozen is None:
        write_json(freeze_path, freeze)
    print(out / 'validation_metrics.csv', flush=True)
    if args.final_test:
        try:
            test_sources = acquire(args.test_raw_dir, TEST, final_test=True)
        except URLError as exc:
            raise SystemExit(f'Final-test public-source acquisition failed before evaluation: {exc}') from exc
        write_json(out / 'test_source_manifest.json', test_sources)
        rows, _ = features(args.test_raw_dir, TEST, out / 'test_audits')
        test = rows.loc[eligible(rows)]
        if set(test.season) != set(TEST) or test.duplicated(KEYS).any():
            raise ValueError('Final-test seasons or common keys are incomplete')
        write_results(predictions(test, models), out, 'test')
        print(out / 'test_metrics.csv', flush=True)


if __name__ == '__main__':
    main()
