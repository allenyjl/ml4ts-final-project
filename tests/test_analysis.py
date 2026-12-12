import numpy as np
import pandas as pd

from checkpoint.analysis import lagged_sack_rate, paired_intervals


def test_sack_rate_uses_sums_last_observed_team_and_prior_games():
    games = pd.DataFrame({
        'team': ['A'] * 5 + ['B'], 'season': [2023] * 6,
        'week': [1, 2, 4, 5, 6, 5],
        'kickoff_utc': pd.to_datetime(['2023-09-01', '2023-09-08', '2023-09-22',
                                      '2023-09-29', '2023-10-06', '2023-09-29'], utc=True),
        'attempts': [100, 19, 18, 17, 1, 1],
        'sacks_suffered': [0, 1, 2, 3, 99, 99],
    })
    rows = pd.DataFrame({
        'context_team': ['A', 'A', 'A'], 'team': ['B'] * 3, 'season': [2023] * 3,
        'week': [6, 6, 6],
        'forecast_origin_utc': pd.to_datetime(['2023-10-03', '2023-09-28', '2023-10-03'], utc=True),
    })
    assert np.allclose(lagged_sack_rate(games, rows), [6/60, 3/140, 6/60])
    games.loc[games.week.eq(4), 'sacks_suffered'] = np.nan
    assert lagged_sack_rate(games, rows).isna().all()


def test_constant_paired_improvement_stays_constant_through_resampling():
    rows = pd.DataFrame({
        'season': [2023] * 5, 'week': [4, 4, 5, 6, 7],
        'game_id': ['g1', 'g1', 'g2', 'g3', 'g4'], 'team': ['A', 'B', 'A', 'A', 'A'],
        'difference': [0.25] * 5,
    })
    intervals = paired_intervals(rows)
    assert set(intervals.method) == {'three_week_blocks', 'game', 'team_game'}
    assert (intervals[['estimate', 'lower', 'upper']] == 0.25).all().all()


def test_coverage_keeps_unknown_history_in_both_denominators():
    from checkpoint.analysis import coverage

    rows = pd.DataFrame(dict(
        position=['TE', 'TE'], player_id=['a', 'b'], prior_games=[1, 3],
        recent_ppr=[np.nan, 0.], recent_carries=[np.nan, 0.], recent_targets=[np.nan, 0.],
        fantasy_points_ppr=[0., 0.],
    ))
    report = coverage(rows)
    assert report.groupby('dimension').assembled.sum().eq(2).all()
    unknown = report.loc[report.band.eq('unknown history')]
    assert unknown.assembled.eq(1).all() and unknown.scored.eq(0).all()
