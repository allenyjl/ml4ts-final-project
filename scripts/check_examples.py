#!/usr/bin/env python3
"""Worked arithmetic/timing checks using raw sources, separate from model helpers."""
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import pandas as pd

root=Path(__file__).resolve().parents[1]
raw=root/'data/raw'
out=root/'outputs/spot_checks'
out.mkdir(parents=True,exist_ok=True)
manifest=json.loads((raw/'source_manifest.json').read_text())
for item in manifest['files']:
    assert item['acquisition']=='public_download'
    assert sha256((raw/item['path']).read_bytes()).hexdigest()==item['sha256']

stats=pd.read_parquet(raw/'player_stats/2023.parquet')
stats=stats[stats.season_type.eq('REG')]
cmc=stats[stats.player_id.eq('00-0033280')].set_index('week')
assert cmc.index.is_unique
# Component values checked against the official 49ers game log, including the
# week-7 lost fumble. These expectations do not call the production scorer.
expected={6:(43,9,3,0,1,0,'14.2'),7:(45,51,3,1,1,1,'22.6'),
          8:(54,64,6,1,1,0,'29.8'),10:(95,47,6,0,0,0,'20.2')}
components=[]
for week,(rush,rec_yds,receptions,rush_td,rec_td,lost,want) in expected.items():
    r=cmc.loc[week]
    assert (r.rushing_yards,r.receiving_yards,r.receptions,r.rushing_tds,r.receiving_tds)==(rush,rec_yds,receptions,rush_td,rec_td)
    assert r.rushing_fumbles_lost+r.receiving_fumbles_lost+r.sack_fumbles_lost==lost
    for field in ['passing_yards','passing_tds','passing_interceptions','special_teams_tds',
                  'passing_2pt_conversions','rushing_2pt_conversions','receiving_2pt_conversions']:
        assert r[field]==0,field
    ppr=Decimal(rush)/10+Decimal(rec_yds)/10+Decimal(receptions)+6*Decimal(rush_td+rec_td)-2*Decimal(lost)
    assert ppr==Decimal(want)
    assert abs(ppr-Decimal(str(r.fantasy_points_ppr)))<Decimal('1e-10')
    components.append({'player':'Christian McCaffrey','season':2023,'week':week,'rushing_yards':rush,
                       'receiving_yards':rec_yds,'receptions':receptions,'rushing_tds':rush_td,
                       'receiving_tds':rec_td,'lost_fumbles':lost,'reconstructed_ppr':str(ppr)})

schedules=pd.read_parquet(raw/'schedules/2023.parquet')
schedules=schedules[schedules.game_type.eq('REG')]
sf=schedules[(schedules.home_team.eq('SF'))|schedules.away_team.eq('SF')]
assert sf[sf.week.eq(9)].empty,'SF had a week-9 game'
assert sf[sf.week.lt(10)].sort_values('week').tail(3).week.tolist()==[6,7,8]
latest=schedules[schedules.week.eq(9)].sort_values(['gameday','gametime']).iloc[-1]
assert str(latest.gameday)=='2023-11-06'
origin=pd.Timestamp(str(latest.gameday),tz='UTC')+pd.Timedelta(days=1,hours=18)
assert origin==pd.Timestamp('2023-11-07 18:00:00Z')
prior=sf[sf.week.isin([6,7,8])].copy()
prior['kickoff_utc']=pd.to_datetime(prior.gameday.astype(str)+' '+prior.gametime.astype(str)).dt.tz_localize('America/New_York').dt.tz_convert('UTC')
assert (prior.kickoff_utc<origin).all()
target_game=sf[sf.week.eq(10)].iloc[0]
target_kickoff=pd.Timestamp(str(target_game.gameday)+' '+str(target_game.gametime),tz='America/New_York').tz_convert('UTC')
assert target_kickoff==pd.Timestamp('2023-11-12 18:00:00Z') and origin<target_kickoff
baseline=(Decimal('14.2')+Decimal('22.6')+Decimal('29.8'))/3
assert baseline==Decimal('22.2')
absolute_error=abs(baseline-Decimal('20.2'))
assert absolute_error==Decimal('2.0')
features=pd.read_parquet(root/'data/processed/player_features.parquet')
f=features[features.player_id.eq('00-0033280')&features.season.eq(2023)&features.week.eq(10)].iloc[0]
assert f.history_weeks=='6|7|8' and f.context_team=='SF' and f.input_position=='RB'
for field,source in [('recent_ppr','fantasy_points_ppr'),('recent_carries','carries'),
                     ('recent_targets','targets'),('recent_receptions','receptions'),
                     ('recent_rushing_yards','rushing_yards'),('recent_receiving_yards','receiving_yards')]:
    value=cmc.loc[[6,7,8],source].sum()/3
    assert abs(float(f[field])-float(value))<1e-10,field
passing=stats[stats.team.eq('SF')&stats.week.isin([6,7,8])]
attempts=int(passing.attempts.sum());yards=int(passing.passing_yards.sum());tds=int(passing.passing_tds.sum())
assert (attempts,yards,tds)==(88,762,3)
assert f.qb_history_weeks=='6|7|8'
assert abs(f.qb_yards_per_attempt-yards/attempts)<1e-12
assert abs(f.qb_td_rate-tds/attempts)<1e-12
pred=pd.read_csv(root/'outputs/checkpoint/predictions.csv')
pred=pred[pred.player_id.eq('00-0033280')&pred.season.eq(2023)&pred.week.eq(10)].iloc[0]
assert Decimal(str(pred.prediction_recent_average))==baseline
assert Decimal(str(pred.fantasy_points_ppr))==Decimal('20.2')

old=pd.read_parquet(raw/'player_stats/2018.parquet')
ap=old[old.player_id.eq('00-0025394')&old.season_type.eq('REG')&old.week.eq(1)].iloc[0]
assert ap.player_display_name=='Adrian Peterson'
assert (ap.rushing_yards,ap.receiving_yards,ap.receptions,ap.rushing_tds,ap.receiving_tds)==(96,70,2,1,0)
assert (ap.rushing_fumbles_lost,ap.receiving_fumbles_lost,ap.sack_fumbles_lost)==(0,1,0)
for field in ['passing_yards','passing_tds','passing_interceptions','special_teams_tds',
              'passing_2pt_conversions','rushing_2pt_conversions','receiving_2pt_conversions']:
    assert ap[field]==0,field
peterson=Decimal('9.6')+Decimal('7.0')+Decimal('2')+Decimal('6')-Decimal('2')
assert peterson==Decimal('22.6')
assert abs(peterson-Decimal(str(ap.fantasy_points_ppr)))<Decimal('1e-10')

pd.DataFrame(components).to_csv(out/'forecast_components.csv',index=False)
prior[['game_id','week','gameday','gametime','kickoff_utc']].sort_values('week').to_csv(out/'forecast_timing.csv',index=False)
result={'status':'PASS','forecast':{'player':'Christian McCaffrey','season':2023,'target_week':10,
        'history_weeks':[6,7,8],'bye_week':9,'origin_utc':str(origin),'target_kickoff_utc':str(target_kickoff),
        'prior_ppr':['14.2','22.6','29.8'],'baseline_ppr':str(baseline),'target_ppr':'20.2',
        'absolute_error_ppr':str(absolute_error),'prior_team_passing_yards':yards,'prior_team_pass_attempts':attempts,
        'prior_team_passing_tds':tds,'qb_yards_per_attempt':yards/attempts,'qb_td_rate':tds/attempts},
        'scoring':{'player':'Adrian Peterson','season':2018,'week':1,'game_id':str(ap.game_id),
                   'rushing_yards':96,'receiving_yards':70,'receptions':2,'rushing_tds':1,
                   'receiving_fumbles_lost':1,'formula':'9.6 + 7.0 + 2 + 6 - 2','ppr':str(peterson)},
        'primary_sources':[
           'https://www.49ers.com/team/players-roster/christian-mccaffrey/logs/2023/reg/',
           'https://static.clubs.nfl.com/image/upload/saints/xhuwrvhh9qiwrfjuugfs.pdf#page=69',
           'https://static.clubs.nfl.com/image/upload/saints/xhuwrvhh9qiwrfjuugfs.pdf#page=71',
           'https://static.clubs.nfl.com/image/upload/saints/xhuwrvhh9qiwrfjuugfs.pdf#page=83'],
        'scope':'Raw-table arithmetic and timing cross-checks; displayed game statistics compared with official team records. Historical publication timestamps and other games are not established by these examples.'}
(out/'worked_examples.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
