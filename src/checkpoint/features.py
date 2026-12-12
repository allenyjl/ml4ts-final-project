"""Only prior played games enter a forecast; season boundaries reset histories."""
import numpy as np
import pandas as pd

PLAYER_INPUTS = {
    'fantasy_points_ppr': 'recent_ppr', 'carries': 'recent_carries',
    'targets': 'recent_targets', 'receptions': 'recent_receptions',
    'rushing_yards': 'recent_rushing_yards', 'receiving_yards': 'recent_receiving_yards',
}
QB_INPUTS = ['qb_yards_per_attempt', 'qb_td_rate', 'qb_short_history', 'qb_missing']
KEYS = ['player_id', 'season', 'week']


def player_features(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.duplicated(KEYS).any():
        raise ValueError('Duplicate player-season-week keys')
    f = rows.sort_values(KEYS).reset_index(drop=True).copy()
    group = f.groupby(['player_id', 'season'], sort=False)
    f['prior_games'] = group.cumcount()
    for source, dest in PLAYER_INPUTS.items():
        f[dest] = group[source].transform(lambda x: x.shift().rolling(3, min_periods=3).mean())
    f['context_team'] = group.team.shift()
    f['input_position'] = group.position.shift()
    f['history_weeks'] = ''
    f['history_game_ids'] = ''
    for _, part in group:
        indices = part.index.to_list()
        for i, idx in enumerate(indices):
            prev = f.loc[indices[max(0,i-3):i]]
            f.loc[idx, 'history_weeks'] = '|'.join(prev.week.astype(str))
            f.loc[idx, 'history_game_ids'] = '|'.join(prev.game_id.astype(str))
    return f


def team_features(team_games: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    if team_games.duplicated(['team','season','week']).any():
        raise ValueError('Duplicate team-season-week keys')
    groups = {key: group.sort_values('week') for key, group in team_games.groupby(['team','season'])}
    result = []
    for row in rows.itertuples():
        group = groups.get((row.context_team, row.season))
        prior = group[group.week < row.week].tail(3) if group is not None else pd.DataFrame()
        attempts = prior.attempts.sum(min_count=1) if len(prior) else np.nan
        available = pd.notna(attempts) and attempts > 0
        result.append({
            'qb_yards_per_attempt': prior.passing_yards.sum(min_count=1)/attempts if available else np.nan,
            'qb_td_rate': prior.passing_tds.sum(min_count=1)/attempts if available else np.nan,
            'qb_short_history': int(len(prior) < 3), 'qb_missing': int(not available),
            'qb_history_weeks': '|'.join(prior.week.astype(str)) if len(prior) else '',
        })
    return pd.DataFrame(result, index=rows.index)
