"""Public sources, frozen cache manifests, identifier checks, and schedule timing."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
import pandas as pd

BASE = 'https://github.com/nflverse/nflverse-data/releases/download/'
URLS = {
    'player_stats': BASE+'stats_player/stats_player_week_{year}.parquet',
    'snap_counts': BASE+'snap_counts/snap_counts_{year}.parquet',
    'schedules': BASE+'schedules/games.parquet',
    'ff_playerids': 'https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_playerids.csv',
}


def id_crosswalk(raw: pd.DataFrame):
    pairs = raw[['pfr_id','gsis_id']].dropna().drop_duplicates()
    ambiguous = pairs[pairs.duplicated('pfr_id',keep=False)].copy()
    return pairs[~pairs.pfr_id.isin(ambiguous.pfr_id)].copy(), ambiguous


def schedule_timing(schedules: pd.DataFrame) -> pd.DataFrame:
    d = schedules[schedules.game_type.eq('REG') & schedules.home_score.notna() & schedules.away_score.notna()].copy()
    if d.duplicated('game_id').any():
        raise ValueError('Duplicate schedule game IDs')
    local = pd.to_datetime(d.gameday.astype(str)+' '+d.gametime.astype(str))
    d['kickoff_utc'] = local.dt.tz_localize('America/New_York').dt.tz_convert('UTC')
    last_dates = d.groupby(['season','week']).gameday.max()
    origins = {(season, week+1): pd.Timestamp(str(day),tz='UTC')+pd.Timedelta(days=1,hours=18)
               for (season,week),day in last_dates.items()}
    d['forecast_origin_utc'] = pd.to_datetime([origins.get((r.season,r.week),pd.NaT) for r in d.itertuples()],utc=True)
    present = d.forecast_origin_utc.notna()
    if (d.loc[present,'forecast_origin_utc'] >= d.loc[present,'kickoff_utc']).any():
        raise ValueError('Forecast cutoff does not precede target kickoff')
    return d


def acquire(raw_dir: Path, seasons: list[int], *, final_test=False):
    """Download public sources into this project and freeze this acquisition.

    Reuse is limited to this project's own independently downloaded files.
    Imported project caches and legacy manifests are rejected.
    """
    if final_test:
        if seasons != [2024, 2025]:
            raise ValueError('Final-test acquisition must cover exactly 2024–2025')
    elif not seasons or any(y >= 2024 for y in seasons):
        raise ValueError('Reserved test data must not be acquired by checkpoint')
    manifest_path = raw_dir/'source_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('schema_version') != 2 or not manifest.get('files') or any(
            item.get('acquisition') != 'public_download' for item in manifest['files']
        ):
            raise ValueError('Sources must be independently downloaded for this project; imported cache rejected')
        if manifest['seasons'] != seasons:
            raise ValueError('Frozen manifest seasons differ; use another raw directory')
        for item in manifest['files']:
            p = raw_dir/item['path']
            if sha256(p.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(f'Frozen source hash mismatch: {p}')
        return manifest
    raw_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for kind in ['player_stats','snap_counts','schedules','ff_playerids']:
        for year in (seasons if kind != 'ff_playerids' else [None]):
            relative = Path(kind)/f'{year}.parquet' if year else Path('ff_playerids.parquet')
            dest = raw_dir/relative
            dest.parent.mkdir(parents=True,exist_ok=True)
            source_url = URLS[kind].format(year=year)
            with urlopen(source_url,timeout=120) as response:
                body = response.read()
            retrieved = datetime.now(timezone.utc).isoformat()
            frame = (pd.read_csv(BytesIO(body),usecols=['pfr_id','gsis_id'])
                     if kind == 'ff_playerids' else pd.read_parquet(BytesIO(body)))
            if year is not None:
                frame = frame[frame.season.eq(year)]
            frame.to_parquet(dest,index=False)
            entries.append({'path':str(relative),'source_url':source_url,
                            'acquisition':'public_download','retrieved_utc':retrieved,
                            'source_payload_sha256':sha256(body).hexdigest(),
                            'sha256':sha256(dest.read_bytes()).hexdigest(),
                            'original_publication_utc':None,'bytes':dest.stat().st_size})
    manifest = {'schema_version':2,'seasons':seasons,'files':entries,
                'note':'Direct public-source acquisition for this project. Historical as-of publication vintage is unknown.'}
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest
