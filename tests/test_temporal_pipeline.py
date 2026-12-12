"""Fixtures are hand-derived; catch current-game leakage and sample drift."""
import numpy as np
import pandas as pd
import pytest
from checkpoint.features import player_features, team_features
from checkpoint.data import participation_rows, scoring_points
from checkpoint.evaluate import evaluate


def games():
    return pd.DataFrame({
        'player_id': ['a'] * 5 + ['b'] * 4,
        'season': [2023] * 9,
        'week': [1, 2, 4, 5, 6, 1, 2, 3, 4],
        'team': ['A', 'A', 'A', 'B', 'B'] + ['B'] * 4,
        'position': ['RB'] * 9,
        'fantasy_points_ppr': [3., 6., 0., 90., 12., 100., 100., 100., 5.],
        'carries': [1.] * 9, 'targets': [2.] * 9, 'receptions': [1.] * 9,
        'rushing_yards': [10.] * 9, 'receiving_yards': [5.] * 9,
        'game_id': [str(i) for i in range(9)],
    })


def test_player_history_skips_missing_weeks_includes_zero_and_retains_transfers():
    f = player_features(games()).set_index(['player_id', 'week'])
    assert f.loc[('a', 5), 'recent_ppr'] == 3.
    assert f.loc[('a', 5), 'history_weeks'] == '1|2|4'
    assert f.loc[('a', 5), 'context_team'] == 'A'
    assert f.loc[('a', 6), 'recent_ppr'] == 32.
    assert f.loc[('b', 4), 'recent_ppr'] == 100.
    assert f.loc[('a', 4), 'prior_games'] == 2
    assert np.isnan(f.loc[('a', 4), 'recent_ppr'])


def test_current_future_values_do_not_change_inputs_and_seasons_reset():
    d = games()
    before = player_features(d)
    d.loc[(d.player_id == 'a') & (d.week >= 5), 'fantasy_points_ppr'] = 9999.
    after = player_features(d)
    assert before.loc[3, 'recent_ppr'] == after.loc[3, 'recent_ppr']
    next_season = games().iloc[:1].assign(season=2024)
    f = player_features(pd.concat([games(), next_season], ignore_index=True))
    assert f[f.season == 2024].prior_games.item() == 0


def test_duplicate_keys_rejected():
    with pytest.raises(ValueError, match='Duplicate'):
        player_features(pd.concat([games(), games().iloc[:1]]))


def test_team_features_use_only_prior_games_and_ratio_of_totals():
    t = pd.DataFrame({'team': ['A'] * 4, 'season': [2023] * 4,
                      'week': [1, 2, 4, 5], 'attempts': [10., 20., 30., 100.],
                      'passing_yards': [100., 100., 100., 9000.],
                      'passing_tds': [1., 1., 1., 20.]})
    f = team_features(t, pd.DataFrame({'context_team': ['A', 'A'], 'season': [2023, 2023], 'week': [5, 3]}))
    assert f.loc[0, 'qb_yards_per_attempt'] == 5.
    assert f.loc[0, 'qb_td_rate'] == .05
    assert f.loc[0, 'qb_history_weeks'] == '1|2|4'
    assert f.loc[1, 'qb_yards_per_attempt'] == pytest.approx(200/30)
    assert f.loc[1, 'qb_short_history'] == 1


def test_participation_preserves_unknown_production_instead_of_inventing_zeros():
    snaps = pd.DataFrame({'player_id': ['a', 'b', 'c'], 'season': [2023]*3, 'week': [1]*3,
                          'team': ['A']*3, 'position': ['RB']*3, 'game_id': ['g']*3,
                          'offense_snaps': [10., 0., 0.], 'defense_snaps': [0.]*3,
                          'st_snaps': [0., 4., 0.], 'player_name': ['a','b','c']})
    stats = games().iloc[:1].assign(week=1,game_id='g',fantasy_points_ppr=np.nan)
    f = participation_rows(snaps, stats).set_index('player_id')
    assert set(f.index) == {'a','b'}
    assert np.isnan(f.loc['b', 'fantasy_points_ppr'])
    assert np.isnan(f.loc['b', 'carries'])
    assert f.loc['b', 'missing_stat_row']
    assert np.isnan(f.loc['a', 'fantasy_points_ppr'])


def test_scoring_handles_passing_returns_two_points_and_lost_fumbles():
    d = pd.DataFrame({k: [0.] for k in [
        'passing_yards','passing_tds','passing_interceptions','rushing_yards',
        'receiving_yards','rushing_tds','receiving_tds','special_teams_tds',
        'passing_2pt_conversions','rushing_2pt_conversions','receiving_2pt_conversions',
        'sack_fumbles_lost','rushing_fumbles_lost','receiving_fumbles_lost','receptions']})
    d.loc[0, ['passing_yards','passing_tds','passing_interceptions','rushing_yards',
              'receiving_yards','rushing_tds','special_teams_tds','receiving_2pt_conversions',
              'rushing_fumbles_lost','receptions']] = [25.,1.,1.,10.,20.,1.,1.,1.,1.,3.]
    assert scoring_points(d).item() == 21.


def test_evaluation_uses_training_only_preprocessing_and_common_cases():
    d = player_features(games()).dropna(subset=['recent_ppr']).copy()
    train = d.assign(season=2022)
    val = d.assign(season=2023)
    val.loc[val.index[0], 'recent_carries'] = 1_000_000.
    both = pd.concat([train,val],ignore_index=True)
    both['qb_yards_per_attempt'] = 7.
    both['qb_td_rate'] = .04
    both['qb_short_history'] = 0
    both['qb_missing'] = 0
    predictions, metrics, tuning, models = evaluate(both, [2022], 2023)
    assert len(predictions) == 3
    assert set(metrics.model) == {'recent_average','ridge_player','ridge_player_qb'}
    assert set(metrics.n) == {3}
    scaler = models['ridge_player'].named_steps['preprocess'].named_transformers_['numeric'].named_steps['scale']
    assert scaler.mean_[1] == 1.
    assert not predictions.filter(like='prediction_').isna().any().any()
    with pytest.raises(ValueError, match='reserved'):
        evaluate(both, [2022], 2024)
    with pytest.raises(ValueError, match='chronological'):
        evaluate(both, [2023], 2023)


def test_crosswalk_rejects_conflicts_and_keeps_unmatched_visible():
    from checkpoint.sources import id_crosswalk
    raw = pd.DataFrame({'pfr_id':['x','x','y','y','z'], 'gsis_id':['1','1','2','3',None]})
    clean, ambiguous = id_crosswalk(raw)
    assert clean.to_dict('records') == [{'pfr_id':'x','gsis_id':'1'}]
    assert set(ambiguous.pfr_id) == {'y'}


def test_schedule_cutoff_and_cancelled_games():
    from checkpoint.sources import schedule_timing
    d = pd.DataFrame({'game_id':['one','two','cancelled'], 'season':[2023]*3,
                      'week':[1,2,1], 'game_type':['REG']*3,
                      'gameday':['2023-09-11','2023-09-14','2023-09-12'],
                      'gametime':['20:15','20:20','20:00'],
                      'home_score':[10.,20.,np.nan], 'away_score':[5.,10.,np.nan]})
    f = schedule_timing(d)
    row = f[f.week==2].iloc[0]
    assert row.forecast_origin_utc == pd.Timestamp('2023-09-12 18:00:00Z')
    assert row.kickoff_utc == pd.Timestamp('2023-09-15 00:20:00Z')
    assert 'cancelled' not in set(f.game_id)


def test_source_manifest_rejects_changed_cache(tmp_path):
    from checkpoint.sources import acquire
    import json, hashlib
    f = tmp_path/'sample.bin'
    f.write_bytes(b'original')
    (tmp_path/'source_manifest.json').write_text(json.dumps({
        'schema_version':2, 'seasons':[2023], 'files':[{'path':'sample.bin','acquisition':'public_download','sha256':hashlib.sha256(b'original').hexdigest()}]}))
    assert acquire(tmp_path,[2023])['seasons'] == [2023]
    f.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):
        acquire(tmp_path,[2023])


@pytest.mark.parametrize("missing_field", [None, "fantasy_points_ppr", "passing_yards"])
def test_pipeline_prevents_outcome_leakage_and_writes_expected_artifacts(tmp_path, missing_field):
    from checkpoint.data import build_dataset
    # Two seasons; include an appearance without any box-score production.
    for kind in ['player_stats','snap_counts','schedules']:
        (tmp_path/kind).mkdir()
    pd.DataFrame({'pfr_id':['p'], 'gsis_id':['a']}).to_parquet(tmp_path/'ff_playerids.parquet')
    scoring_fields = ['passing_yards','passing_tds','passing_interceptions','rushing_tds',
                      'receiving_tds','special_teams_tds','passing_2pt_conversions',
                      'rushing_2pt_conversions','receiving_2pt_conversions','sack_fumbles_lost',
                      'rushing_fumbles_lost','receiving_fumbles_lost']
    for year in [2022,2023]:
        stats = games().iloc[:4].copy().assign(season=year,week=[1,2,3,4],team='A')
        stats['season_type']='REG'
        stats['attempts']=0.
        for col in scoring_fields: stats[col]=0.
        stats['fantasy_points_ppr']=2.5
        if missing_field is not None:
            stats.loc[stats.index[0],missing_field]=np.nan
        stats.iloc[[0,1,3]].to_parquet(tmp_path/f'player_stats/{year}.parquet')
        pd.DataFrame({'pfr_player_id':['p']*4,'season':[year]*4,'week':[1,2,3,4],
                      'team':['A']*4,'position':['RB']*4,'game_id':[f'{year}_{i}' for i in range(1,5)],
                      'offense_snaps':[1.]*4,'defense_snaps':[0.]*4,'st_snaps':[0.]*4,
                      'player':['Example']*4,'game_type':['REG']*4}).to_parquet(tmp_path/f'snap_counts/{year}.parquet')
        pd.DataFrame({'game_id':[f'{year}_{i}' for i in range(1,5)],'season':[year]*4,'week':[1,2,3,4],
                      'game_type':['REG']*4,'gameday':[f'{year}-09-{i:02d}' for i in [3,10,17,24]],
                      'gametime':['13:00']*4,'home_score':[10.]*4,'away_score':[0.]*4,
                      'home_team':['A']*4,'away_team':['B']*4}).to_parquet(tmp_path/f'schedules/{year}.parquet')
    out=tmp_path/'outputs'; out.mkdir()
    rows = build_dataset(tmp_path,[2022,2023],out)
    target = rows[(rows.season==2023)&(rows.week==4)].iloc[0]
    # Week 3 is a known appearance but its outcome is unknown. Do not skip it
    # or fabricate zero when constructing the last three played games.
    assert np.isnan(target.recent_ppr)
    assert target.history_weeks == '1|2|3'
    assert (out/'data_audit.csv').is_file()
    assert (out/'scoring_audit.csv').is_file()
    assert (out/'alignment_audit.json').is_file()


def test_acquisition_rejects_imported_data_even_when_hashes_match(tmp_path):
    from checkpoint.sources import acquire
    import json, hashlib
    f = tmp_path/'sample.bin'; f.write_bytes(b'original')
    (tmp_path/'source_manifest.json').write_text(json.dumps({
        'seasons':[2023], 'files':[{'path':'sample.bin','acquisition':'local_cache_copy',
        'sha256':hashlib.sha256(b'original').hexdigest()}]}))
    with pytest.raises(ValueError,match='independent'):
        acquire(tmp_path,[2023])


def test_direct_download_records_standalone_provenance_and_reuses_only_own_files(tmp_path, monkeypatch):
    from checkpoint.sources import acquire
    import checkpoint.sources as sources
    from io import BytesIO
    table = BytesIO()
    pd.DataFrame({'season':[2023]}).to_parquet(table,index=False)
    requested=[]
    def public_response(url,timeout):
        requested.append(url)
        if url.endswith('.csv'):
            return BytesIO(b'pfr_id,gsis_id,unused\np,a,ignored\n')
        return BytesIO(table.getvalue())
    monkeypatch.setattr(sources,'urlopen',public_response)
    manifest=acquire(tmp_path,[2023])
    assert len(requested)==4
    assert all(x['acquisition']=='public_download' for x in manifest['files'])
    assert all(x['retrieved_utc'] and x['source_url'].startswith('https://') for x in manifest['files'])
    assert pd.read_parquet(tmp_path/'ff_playerids.parquet').columns.tolist()==['pfr_id','gsis_id']
    requested.clear()
    assert acquire(tmp_path,[2023]) == manifest
    assert requested==[]
