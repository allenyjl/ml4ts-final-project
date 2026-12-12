"""Coverage and paired comparisons for the Analysis Complete milestone."""
import re
import unicodedata

import numpy as np
import pandas as pd

from checkpoint.features import KEYS
from checkpoint.sources import schedule_timing


def eligible(rows):
    return rows.prior_games.ge(3) & rows.recent_ppr.notna() & rows.fantasy_points_ppr.notna()


def lagged_sack_rate(games, rows):
    """Use scheduled team games, preserving missing denominators within the window."""
    groups = dict(tuple(games.sort_values('week').groupby(['team', 'season'])))
    rates = []
    for row in rows.itertuples():
        group = groups.get((row.context_team, row.season))
        if group is None or pd.isna(row.forecast_origin_utc):
            rates.append(np.nan)
            continue
        prior = group.loc[(group.week < row.week) & (group.kickoff_utc < row.forecast_origin_utc)]
        counts = prior.tail(3)[['attempts', 'sacks_suffered']]
        totals = counts.sum(skipna=False)
        denominator = totals.sum(skipna=False)
        rates.append(totals.sacks_suffered / denominator if denominator > 0 else np.nan)
    return pd.Series(rates, index=rows.index, name='sack_rate')


def sack_counts(stats, schedules):
    columns = ['attempts', 'sacks_suffered']
    counts = stats[columns].stack()
    if (~np.isfinite(counts) | counts.lt(0) | counts.mod(1).ne(0)).any():
        raise ValueError('Invalid passing counts')
    sched = schedule_timing(schedules)
    games = pd.concat([
        sched[['season', 'week', 'game_id', 'kickoff_utc', side + '_team']]
        .rename(columns={side + '_team': 'team'}) for side in ['home', 'away']
    ], ignore_index=True)
    for frame in [games, stats]:
        frame['team'] = frame.team.replace({'OAK': 'LV', 'LAR': 'LA', 'SD': 'LAC', 'JAC': 'JAX'})
    keys = ['season', 'week', 'game_id', 'team']
    totals = stats.groupby(keys)[columns].agg(lambda values: values.sum(skipna=False)).reset_index()
    unmatched = totals.merge(games[keys], on=keys, how='left', indicator=True)
    if unmatched.loc[unmatched._merge.eq('left_only'), columns].fillna(0).ne(0).any().any():
        raise ValueError('Passing counts outside the completed team schedule')
    if games.duplicated(['team', 'season', 'week']).any():
        raise ValueError('Multiple scheduled games for one team-week')
    return games.merge(totals, on=keys, how='left', validate='one_to_one')


def paired_intervals(rows, repetitions=10_000, seed=4380):
    """Resample paired loss totals and counts, estimating a case-weighted MAE difference."""
    rng = np.random.default_rng(seed)
    intervals = []
    for method, keys in [
        ('three_week_blocks', ['season', 'week']),
        ('game', ['season', 'game_id']),
        ('team_game', ['season', 'game_id', 'team']),
    ]:
        clusters = rows.groupby(keys, sort=True).difference.agg(['sum', 'size'])
        count = len(clusters)
        if method == 'three_week_blocks':
            if rows.season.nunique() != 1 or count < 3:
                raise ValueError('Use one contiguous season with at least three scored weeks')
            if not np.all(np.diff(clusters.index.get_level_values('week')) == 1):
                raise ValueError('Scored weeks must be contiguous')
            starts = rng.integers(count, size=(repetitions, (count + 2) // 3))
            draws = ((starts[..., None] + np.arange(3)) % count).reshape(repetitions, -1)[:, :count]
        else:
            draws = rng.integers(count, size=(repetitions, count))
        estimates = clusters['sum'].to_numpy()[draws].sum(axis=1) / clusters['size'].to_numpy()[draws].sum(axis=1)
        lower, upper = np.quantile(estimates, [.025, .975])
        intervals.append(dict(method=method, clusters=count, estimate=rows.difference.mean(),
                              lower=lower, upper=upper))
    return pd.DataFrame(intervals)


def coverage(rows):
    ppr = pd.cut(rows.recent_ppr, [-np.inf, 5, 10, np.inf],
                 labels=['<5', '5–<10', '10+'], right=False)
    usage = pd.cut(rows.recent_carries + rows.recent_targets, [-np.inf, 3, 8, np.inf],
                   labels=['<3', '3–<8', '8+'], right=False)
    records = []
    for dimension, bands in [('recent_ppr', ppr), ('recent_opportunities', usage)]:
        group = bands.cat.add_categories('unknown history').fillna('unknown history')
        table = rows.assign(band=group, eligible=eligible(rows), known_target=rows.fantasy_points_ppr.notna())
        result = table.groupby(['position', 'band'], observed=True).agg(
            assembled=('player_id', 'size'), scored=('eligible', 'sum'), known_targets=('known_target', 'sum')
        ).reset_index()
        records.append(result.assign(dimension=dimension, fraction_scored=result.scored / result.assembled))
    return pd.concat(records, ignore_index=True)


def name_key(name):
    normalized = unicodedata.normalize('NFKD', str(name).lower())
    return re.sub(r'[^a-z0-9]', '', re.sub(r' (jr|sr|ii|iii|iv)\.?$', '', normalized))


def audit_mismatches(rows, stats, snaps, crosswalk, outside):
    """Inspect source rows in both directions; name matches remain candidates only."""
    stat_groups = dict(tuple(stats.groupby(['season', 'week', 'game_id'])))
    snap_groups = dict(tuple(snaps.groupby(['season', 'week', 'game_id'])))
    stat_players = dict(tuple(stats.groupby('player_id')))
    crosswalk = crosswalk.dropna().drop_duplicates()
    mapped_gsis = crosswalk.groupby('pfr_id').gsis_id.agg(lambda ids: '|'.join(sorted(ids))).to_dict()
    mapped_pfr = crosswalk.groupby('gsis_id').pfr_id.agg(lambda ids: set(ids)).to_dict()
    missing = rows.loc[rows.missing_stat_row, KEYS + ['position', 'game_id', 'player_name', 'pfr_player_id',
                                                     'offense_snaps', 'defense_snaps', 'st_snaps']]
    stat_only = outside[KEYS].merge(stats[KEYS + ['position', 'game_id', 'player_display_name']],
                                    on=KEYS, validate='one_to_one')
    evidence = []
    for direction, frame in [('missing_outcome', missing), ('stats_only', stat_only)]:
        rng = np.random.RandomState(4380)
        strata = frame.sort_values(KEYS).groupby(['season', 'position'])
        sample = pd.concat([part.sample(n=min(2, len(part)), random_state=rng) for _, part in strata])
        for row in sample.sort_values(['season', 'position', 'week', 'player_id']).itertuples():
            key = (row.season, row.week, row.game_id)
            record = dict(direction=direction, season=row.season, week=row.week, game_id=row.game_id,
                          player_id=row.player_id, position=row.position)
            if direction == 'missing_outcome':
                peers = stat_groups.get(key, stats.iloc[:0])
                matched = peers.loc[peers.player_display_name.map(name_key).eq(name_key(row.player_name))]
                # Check the exact weekly key outside this game too.
                existing = stat_players.get(row.player_id, stats.iloc[:0])
                exact = existing.loc[existing.season.eq(row.season) & existing.week.eq(row.week)]
                if not exact.empty:
                    classification, matched = 'exact_weekly_key_discrepancy', exact
                elif not matched.empty:
                    classification = 'same_game_name_other_id'
                elif row.offense_snaps == 0:
                    classification = 'no_offensive_snaps_and_no_weekly_stat'
                else:
                    classification = 'offensive_snaps_but_no_weekly_stat'
                record.update(name=row.player_name, source_pfr_id=row.pfr_player_id,
                              source_offense_snaps=row.offense_snaps, source_defense_snaps=row.defense_snaps,
                              source_st_snaps=row.st_snaps,
                              other_source_ids='|'.join(matched.player_id.astype(str)),
                              other_source_positions='|'.join(matched.position.astype(str)))
            else:
                peers = snap_groups.get(key, snaps.iloc[:0])
                pfr_ids = mapped_pfr.get(row.player_id, set())
                exact = peers.loc[peers.pfr_player_id.isin(pfr_ids)]
                names = peers.loc[peers.player.map(name_key).eq(name_key(row.player_display_name))]
                matched = exact if not exact.empty else names
                if exact.empty:
                    classification = 'same_game_name_crosswalk_gap' if not names.empty else 'no_same_game_snap_match'
                elif not exact.position.isin(['RB', 'WR', 'TE']).any():
                    classification = 'snap_position_outside_scope'
                else:
                    classification = 'snap_key_requires_review'
                record.update(name=row.player_display_name, source_pfr_id='|'.join(sorted(pfr_ids)),
                              other_source_ids='|'.join(matched.pfr_player_id.astype(str)),
                              other_source_positions='|'.join(matched.position.astype(str)),
                              matched_snap_crosswalk_gsis=';'.join(
                                  mapped_gsis.get(pfr, '') for pfr in matched.pfr_player_id))
            evidence.append(dict(record, classification=classification, action='retain_existing_eligibility'))
    return pd.DataFrame(evidence)
