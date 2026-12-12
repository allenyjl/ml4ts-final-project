"""Participation universe and nflverse PPR scoring audit."""
import pandas as pd
from checkpoint.features import KEYS, PLAYER_INPUTS


def scoring_points(d: pd.DataFrame) -> pd.Series:
    return (d.passing_yards/25 + 4*d.passing_tds - 2*d.passing_interceptions
            + (d.rushing_yards+d.receiving_yards)/10
            + 6*(d.rushing_tds+d.receiving_tds+d.special_teams_tds)
            + 2*(d.passing_2pt_conversions+d.rushing_2pt_conversions+d.receiving_2pt_conversions)
            - 2*(d.sack_fumbles_lost+d.rushing_fumbles_lost+d.receiving_fumbles_lost)
            + d.receptions)


def participation_rows(snaps: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Absent stat rows remain unknown; no zero outcomes are invented.

    All three snap types count as participation. Ambiguous IDs must be removed
    before this boundary. Source rows with null outcomes remain null.
    """
    s = snaps[snaps.position.isin(['RB','WR','TE']) &
              (snaps[['offense_snaps','defense_snaps','st_snaps']].sum(axis=1) > 0)].copy()
    if s.player_id.isna().any():
        raise ValueError('Unmapped participation IDs')
    if s.duplicated(KEYS).any() or stats.duplicated(KEYS).any():
        raise ValueError('Duplicate player-season-week keys')
    fields = list(PLAYER_INPUTS)
    f = s.merge(stats[KEYS+fields], on=KEYS, how='left', validate='one_to_one', indicator=True)
    f['missing_stat_row'] = f['_merge'].eq('left_only')
    return f.drop(columns='_merge')


def build_dataset(raw_dir, seasons, output_dir):
    """Build an auditable participation universe and common model feature table."""
    import json
    import numpy as np
    from checkpoint.sources import id_crosswalk, schedule_timing
    from checkpoint.features import player_features, team_features

    def load(kind):
        return pd.concat([pd.read_parquet(raw_dir/kind/f'{year}.parquet') for year in seasons],ignore_index=True)

    def normalize(frame):
        d = frame.copy()
        for col in ['team','home_team','away_team']:
            if col in d:
                d[col] = d[col].replace({'OAK':'LV','LAR':'LA','SD':'LAC','JAC':'JAX'})
        return d

    stats = normalize(load('player_stats'))
    stats = stats[stats.season_type.eq('REG')].copy()
    if stats.duplicated(KEYS).any():
        raise ValueError('Duplicate source weekly-stat keys')
    snaps = normalize(load('snap_counts'))
    snaps = snaps[snaps.game_type.eq('REG') & snaps.position.isin(['RB','WR','TE']) &
                  (snaps[['offense_snaps','defense_snaps','st_snaps']].sum(axis=1)>0)].copy()
    if snaps.duplicated(['pfr_player_id','season','week']).any():
        raise ValueError('Duplicate source snap keys')
    schedules = schedule_timing(normalize(load('schedules')))
    crosswalk, ambiguous = id_crosswalk(pd.read_parquet(raw_dir/'ff_playerids.parquet'))
    ambiguous.to_csv(output_dir/'ambiguous_ids.csv',index=False)
    snaps = snaps.merge(crosswalk,left_on='pfr_player_id',right_on='pfr_id',how='left',validate='many_to_one')
    unmapped = snaps[snaps.gsis_id.isna()].copy()
    unmapped.to_csv(output_dir/'unmapped_participation.csv',index=False)
    mapped = snaps[snaps.gsis_id.notna()].rename(columns={'gsis_id':'player_id','player':'player_name'})
    mapped = mapped.merge(schedules[['game_id','gameday','kickoff_utc','forecast_origin_utc']],
                          on='game_id',how='left',validate='many_to_one',indicator=True)
    unplayed = mapped[mapped['_merge'].eq('left_only')].copy()
    unplayed.to_csv(output_dir/'unmatched_schedule.csv',index=False)
    mapped = mapped[mapped['_merge'].eq('both')].drop(columns='_merge')
    rows = participation_rows(mapped,stats)
    observed = stats[stats.position.isin(['RB','WR','TE'])].copy()
    outside = observed.merge(rows[KEYS],on=KEYS,how='left',indicator=True)
    outside = outside[outside['_merge'].eq('left_only')]
    outside[KEYS+['position','team','fantasy_points_ppr']].to_csv(output_dir/'weekly_stats_without_snap_match.csv',index=False)
    # Full source scoring check, independent of eligibility or model results.
    observed['recomputed_ppr'] = scoring_points(observed)
    observed['scoring_difference'] = observed.fantasy_points_ppr-observed.recomputed_ppr
    observed[KEYS+['fantasy_points_ppr','recomputed_ppr','scoring_difference']].to_csv(output_dir/'scoring_audit.csv',index=False)
    checked_scoring = observed.scoring_difference.dropna()
    if not np.allclose(checked_scoring,0,atol=1e-8):
        raise ValueError('PPR formula audit failed; inspect scoring_audit.csv')
    scoring_columns = ['passing_yards','passing_tds','passing_interceptions','rushing_yards','receiving_yards',
                       'rushing_tds','receiving_tds','special_teams_tds','passing_2pt_conversions',
                       'rushing_2pt_conversions','receiving_2pt_conversions','sack_fumbles_lost',
                       'rushing_fumbles_lost','receiving_fumbles_lost','receptions']
    examples = pd.concat([observed.head(1), observed[observed.special_teams_tds.gt(0)].head(1),
                          observed[observed.rushing_fumbles_lost.gt(0)|observed.receiving_fumbles_lost.gt(0)].head(1)]).drop_duplicates(KEYS)
    examples[KEYS+scoring_columns+['fantasy_points_ppr','recomputed_ppr']].to_csv(output_dir/'scoring_examples.csv',index=False)
    rows = player_features(rows)
    # Team passing includes every passer, regardless of listed position.
    team_games = stats.groupby(['team','season','week'],as_index=False)[['attempts','passing_yards','passing_tds']].sum(min_count=1)
    schedule_teams = pd.concat([
        schedules[['season','week','home_team','kickoff_utc']].rename(columns={'home_team':'team'}),
        schedules[['season','week','away_team','kickoff_utc']].rename(columns={'away_team':'team'})],ignore_index=True)
    team_games = team_games.merge(schedule_teams,on=['team','season','week'],how='inner',validate='one_to_one')
    rows = pd.concat([rows,team_features(team_games,rows)],axis=1)
    if rows.forecast_origin_utc[rows.prior_games.ge(3)].isna().any():
        raise ValueError('Missing forecast origin for eligible cases')
    eligible = rows.prior_games.ge(3) & rows.recent_ppr.notna() & rows.fantasy_points_ppr.notna()
    # Audit every history, not just the example printed in the report.
    kickoff = schedules.set_index('game_id').kickoff_utc.to_dict()
    team_kickoffs = schedule_teams.set_index(['team','season','week']).kickoff_utc.to_dict()
    checks = 0
    for row in rows[eligible].itertuples():
        for game_id in row.history_game_ids.split('|'):
            if not kickoff[game_id] < row.forecast_origin_utc:
                raise ValueError('Player source game is not before forecast origin')
            checks += 1
        if pd.notna(row.context_team):
            for week in filter(None,row.qb_history_weeks.split('|')):
                time = team_kickoffs.get((row.context_team,row.season,int(week)))
                if time is None or not time < row.forecast_origin_utc:
                    raise ValueError('QB source game is not before forecast origin')
    audits = []
    for (year,position), part in snaps.groupby(['season','position']):
        r = rows[rows.season.eq(year)&rows.position.eq(position)]
        box = observed[observed.season.eq(year)&observed.position.eq(position)]
        present = box.merge(r[KEYS],on=KEYS,how='left',indicator=True)
        audits.append({'season':year,'position':position,'snap_participant_rows':len(part),
                       'source_weekly_stat_rows':len(box),
                       'unmapped_snap_rows':int((unmapped.season.eq(year)&unmapped.position.eq(position)).sum()),
                       'unmatched_schedule_rows':int((unplayed.season.eq(year)&unplayed.position.eq(position)).sum()),
                       'assembled_rows':len(r),'unmatched_stat_rows':int(r.missing_stat_row.sum()),
                       'source_stat_rows_outside_position_snap_universe':int(present['_merge'].eq('left_only').sum()),
                       'missing_target_rows':int(r.fantasy_points_ppr.isna().sum()),
                       'short_history_rows':int(r.prior_games.lt(3).sum()),
                       'invalid_recent_history_rows':int((r.prior_games.ge(3)&r.recent_ppr.isna()).sum()),
                       'eligible_rows':int((r.prior_games.ge(3)&r.recent_ppr.notna()&r.fantasy_points_ppr.notna()).sum()),
                       'observed_zero_ppr_rows':int(r.fantasy_points_ppr.eq(0).sum()),
                       'first_game_date':str(r.gameday.min()),'last_game_date':str(r.gameday.max()),
                       'duplicate_player_week_keys':int(r.duplicated(KEYS).sum())})
    pd.DataFrame(audits).to_csv(output_dir/'data_audit.csv',index=False)
    missing = rows[list(PLAYER_INPUTS)+list(PLAYER_INPUTS.values())].isna().sum().rename_axis('field').reset_index(name='missing_rows')
    missing.to_csv(output_dir/'missingness.csv',index=False)
    alignment = {'eligible_rows':int(eligible.sum()),'player_source_game_checks':checks,
                 'current_or_future_source_violations':0,'duplicate_keys':int(rows.duplicated(KEYS).sum()),
                 'stale_team_cases_eligible':int((eligible & rows.context_team.notna() & rows.team.ne(rows.context_team)).sum()),
                 'qb_missing_eligible':int(rows.loc[eligible,'qb_missing'].sum()),
                 'weekly_stat_rows_without_snap_match':len(outside),
                 'scoring_rows_checked':len(checked_scoring),'scoring_rows_uncheckable':int(observed.scoring_difference.isna().sum()),
                 'max_absolute_scoring_difference':float(checked_scoring.abs().max()) if len(checked_scoring) else None,
                 'actual_first_game':str(rows.gameday.min()),'actual_last_game':str(rows.gameday.max()),
                 'reserved_test_loaded':any(year >= 2024 for year in seasons)}
    (output_dir/'alignment_audit.json').write_text(json.dumps(alignment,indent=2)+'\n')
    return rows
