"""Frozen training fits, chronological validation, and identical scored cases."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from checkpoint.features import PLAYER_INPUTS, QB_INPUTS, KEYS


def ridge_model(extras, alpha):
    numeric = list(PLAYER_INPUTS.values())+extras
    preprocess = ColumnTransformer([
        ('numeric', Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),
                              ('scale',StandardScaler())]), numeric),
        ('position',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['position_feature'])])
    return Pipeline([('preprocess', preprocess), ('ridge', Ridge(alpha=alpha))])


def evaluate(rows: pd.DataFrame, train_seasons: list[int], validation_season: int):
    if validation_season >= 2024 or any(y >= 2024 for y in train_seasons):
        raise ValueError('2024–2025 are reserved; checkpoint evaluation is disabled')
    if not train_seasons or max(train_seasons) >= validation_season:
        raise ValueError('Require chronological disjoint training and validation')
    if rows.duplicated(KEYS).any():
        raise ValueError('Duplicate evaluation keys')
    eligible = rows[(rows.prior_games >= 3) & rows.recent_ppr.notna() & rows.fantasy_points_ppr.notna()]
    train = eligible[eligible.season.isin(train_seasons)].copy()
    val = eligible[eligible.season.eq(validation_season)].copy()
    if train.empty or val.empty:
        raise ValueError('Empty training or validation sample')
    # Position at the origin, rather than target-game position.
    train['position_feature'] = train.get('input_position', train.position)
    val['position_feature'] = val.get('input_position', val.position)
    saved = [c for c in ['player_id','player_name','season','week','position','team','context_team',
                         'game_id','gameday','forecast_origin_utc','history_weeks','history_game_ids',
                         'qb_history_weeks','fantasy_points_ppr'] if c in val]
    predictions = val[saved].copy()
    predictions['prediction_recent_average'] = val.recent_ppr.to_numpy()
    tuning, fitted = [], {}
    for name, extras in [('ridge_player', []), ('ridge_player_qb', QB_INPUTS)]:
        candidates = []
        for alpha in [.1, 1., 10., 100.]:
            model = ridge_model(extras, alpha)
            # Each candidate owns an independent fitted preprocessor.
            model = clone(model).fit(train, train.fantasy_points_ppr)
            pred = model.predict(val)
            mae = float(mean_absolute_error(val.fantasy_points_ppr,pred))
            tuning.append({'model':name,'alpha':alpha,'validation_mae':mae,'n':len(val)})
            candidates.append((mae,alpha,model,pred))
        _, _, fitted[name], pred = min(candidates,key=lambda x:(x[0],x[1]))
        predictions['prediction_'+name] = pred
    metrics = []
    for col in predictions.filter(like='prediction_'):
        for position, group in [('ALL',predictions)]+list(predictions.groupby('position')):
            metrics.append({'model':col.removeprefix('prediction_'),'season':validation_season,
                            'position':position,'mae':float(mean_absolute_error(group.fantasy_points_ppr,group[col])),
                            'n':len(group)})
    return predictions, pd.DataFrame(metrics), pd.DataFrame(tuning), fitted
