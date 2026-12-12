#!/usr/bin/env python3
"""Reproduce the checkpoint from this project's independently acquired public data."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
os.environ.setdefault('MPLCONFIGDIR', str(Path('.cache/matplotlib').resolve()))
os.environ.setdefault('XDG_CACHE_HOME', str(Path('.cache').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from checkpoint.sources import acquire
from checkpoint.data import build_dataset
from checkpoint.evaluate import evaluate
from checkpoint.features import PLAYER_INPUTS, QB_INPUTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-seasons',nargs='+',type=int,default=list(range(2018,2023)))
    parser.add_argument('--validation-season',type=int,default=2023)
    parser.add_argument('--raw-dir',type=Path,default=Path('data/raw'))
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/checkpoint'))
    args = parser.parse_args()
    if args.validation_season >= 2024 or max(args.train_seasons) >= args.validation_season:
        parser.error('Use chronological training/validation before reserved 2024–2025')
    seasons = sorted(set(args.train_seasons+[args.validation_season]))
    out = args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    manifest = acquire(args.raw_dir,seasons)
    (out/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Sources frozen and verified',flush=True)
    rows = build_dataset(args.raw_dir,seasons,out)
    print(f'Assembled {len(rows):,} participation rows; timing and scoring audits passed',flush=True)
    Path('data/processed').mkdir(parents=True,exist_ok=True)
    rows.to_parquet('data/processed/player_features.parquet',index=False)
    predictions,metrics,tuning,models = evaluate(rows,args.train_seasons,args.validation_season)
    predictions.to_csv(out/'predictions.csv',index=False,float_format='%.12g')
    metrics.to_csv(out/'metrics.csv',index=False,float_format='%.12g')
    tuning.to_csv(out/'ridge_tuning.csv',index=False,float_format='%.12g')
    # Long form supports common-case weekly and team/game-week summaries.
    long = predictions.melt(id_vars=['season','week','position','team','game_id','fantasy_points_ppr'],
                            value_vars=list(predictions.filter(like='prediction_')),
                            var_name='model',value_name='prediction')
    long['model'] = long.model.str.removeprefix('prediction_')
    long['absolute_error'] = (long.prediction-long.fantasy_points_ppr).abs()
    weekly = long.groupby(['model','season','week'],as_index=False).agg(mae=('absolute_error','mean'),n=('absolute_error','size'))
    weekly.to_csv(out/'weekly_metrics.csv',index=False)
    clusters = long.groupby(['model','season','week','game_id','team'],as_index=False).agg(mae=('absolute_error','mean'),n=('absolute_error','size'))
    clusters.to_csv(out/'team_game_metrics.csv',index=False)
    clusters.groupby('model',as_index=False).agg(mean_team_game_mae=('mae','mean'),team_game_groups=('mae','size')).to_csv(out/'team_game_summary.csv',index=False)
    fig, axes = plt.subplots(2,1,figsize=(9,6),sharex=True,gridspec_kw={'height_ratios':[3,1]},layout='constrained')
    names = {'recent_average':'Previous 3 played games','ridge_player':'Ridge: player','ridge_player_qb':'Ridge: player + team passing'}
    for model,part in weekly.groupby('model',sort=False):
        axes[0].plot(part.week,part.mae,marker='o',markersize=3,label=names[model])
    axes[0].set(ylabel='MAE (PPR points)',title=f'{args.validation_season} validation — identical eligible player-weeks')
    axes[0].legend(fontsize=9); axes[0].grid(alpha=.25)
    counts=weekly[weekly.model.eq('recent_average')]
    axes[1].bar(counts.week,counts.n,color='#8c9eb0')
    axes[1].set(xlabel='NFL regular-season week',ylabel='Cases',xticks=counts.week)
    fig.savefig(out/'weekly_mae.png',dpi=180)
    plt.close(fig)
    # Prefer a recognizable example spanning a bye/missed game, if available.
    eligible = rows[(rows.season==args.validation_season)&(rows.prior_games>=3)&rows.recent_ppr.notna()&rows.fantasy_points_ppr.notna()]
    gaps=eligible[eligible.apply(lambda r:r.week-int(r.history_weeks.split('|')[-1])>1,axis=1)]
    preferred=gaps[gaps.player_name.eq('Christian McCaffrey')]
    example=(preferred if len(preferred) else gaps if len(gaps) else eligible).iloc[0]
    history = rows[(rows.player_id==example.player_id)&(rows.season==example.season)&rows.week.isin([int(x) for x in example.history_weeks.split('|')])].sort_values('week')
    audit=history[['player_id','player_name','season','week','game_id','gameday','kickoff_utc','fantasy_points_ppr']].copy()
    audit['target_week']=int(example.week)
    audit['target_game_id']=example.game_id
    audit['target_game_date']=str(example.gameday)
    audit['forecast_origin_utc']=str(example.forecast_origin_utc)
    audit['baseline_prediction']=float(example.recent_ppr)
    audit['target_ppr']=float(example.fantasy_points_ppr)
    audit.to_csv(out/'feature_audit.csv',index=False)
    example_info = example[['player_id','player_name','season','week','team','context_team','input_position',
                            'history_weeks','qb_history_weeks',*list(PLAYER_INPUTS.values()),*QB_INPUTS]].to_dict()
    run = {'train_seasons':args.train_seasons,'validation_season':args.validation_season,
           'alpha_grid':[.1,1,10,100],'selected_alphas':{name:model.named_steps['ridge'].alpha for name,model in models.items()},
           'training_rows':int(((rows.season.isin(args.train_seasons))&(rows.prior_games>=3)&rows.recent_ppr.notna()&rows.fantasy_points_ppr.notna()).sum()),
           'validation_rows':len(predictions),'first_validation_week':int(predictions.week.min()),
           'last_validation_week':int(predictions.week.max()),'test_evaluated':False,
           'python':sys.version,'packages':{name:importlib.metadata.version(name) for name in ['pandas','numpy','pyarrow','scikit-learn','matplotlib','pytest']},
           'feature_example':example_info,
           'fit_schedule':'Fit 2018–2022 once; frozen preprocessing/coefficients in 2023; histories update weekly.'}
    (out/'run_summary.json').write_text(json.dumps(run,indent=2,default=str)+'\n')
    print(metrics.to_string(index=False),flush=True)
    print(f'Outputs: {out}; test seasons were not loaded or scored.',flush=True)


if __name__=='__main__':
    main()
