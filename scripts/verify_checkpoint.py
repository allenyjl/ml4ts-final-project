#!/usr/bin/env python3
"""Independent stdlib recomputation of exported MAE and frozen-run equality."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


def main():
    out = Path('outputs/checkpoint')
    if not (out/'predictions.csv').is_file():
        raise FileNotFoundError('No current checkpoint results. Complete independent acquisition and both pipeline runs first.')
    with (out/'predictions.csv').open() as f:
        predictions = list(csv.DictReader(f))
    with (out/'metrics.csv').open() as f:
        metrics = list(csv.DictReader(f))
    keys = [(r['player_id'],r['season'],r['week']) for r in predictions]
    assert len(keys) == len(set(keys)), 'Duplicate scored cases'
    assert all(r['season']=='2023' for r in predictions), 'Unexpected scored season'
    max_error=0.
    for metric in metrics:
        subset=[r for r in predictions if metric['position']=='ALL' or r['position']==metric['position']]
        errors=[abs(float(r['fantasy_points_ppr'])-float(r['prediction_'+metric['model']])) for r in subset]
        calculated=math.fsum(errors)/len(errors)
        discrepancy=abs(calculated-float(metric['mae']))
        assert len(subset)==int(metric['n'])
        assert discrepancy<1e-9, (metric,calculated)
        max_error=max(max_error,discrepancy)
    with (out/'feature_audit.csv').open() as f:
        example=list(csv.DictReader(f))
    mean=math.fsum(float(r['fantasy_points_ppr']) for r in example)/3
    assert len(example)==3 and abs(mean-float(example[0]['baseline_prediction']))<1e-10
    manifest=json.loads((out/'source_manifest.json').read_text())
    assert manifest.get('schema_version') == 2, 'Independent acquisition manifest required'
    assert all(item.get('acquisition') == 'public_download' for item in manifest['files']), 'Imported data is not permitted'
    for item in manifest['files']:
        path=Path('data/raw')/item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'], str(path)
    # Exact comparisons exclude logs; frozen manifest has stable acquisition times.
    reproduced=[]
    for path in sorted(out.iterdir()):
        if path.suffix not in ['.csv','.json','.png'] or path.name=='verification.json':
            continue
        second=Path('outputs/reproduction')/path.name
        assert second.is_file(), second
        assert path.read_bytes()==second.read_bytes(), f'Non-reproduced artifact: {path.name}'
        reproduced.append(path.name)
    results={'status':'PASS','source_acquisition':'direct_public_download','validation_rows':len(predictions),'metric_groups_recomputed':len(metrics),
             'maximum_exported_mae_discrepancy':max_error,'timing_example_average':mean,
             'frozen_source_files_verified':len(manifest['files']),
             'artifacts_reproduced_exactly':reproduced,'test_seasons_scored':False,
             'scope':'Independent CSV arithmetic + hashes + exact frozen-input reproduction; not independent source verification.'}
    (out/'verification.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    try:
        main()
    except (AssertionError, FileNotFoundError) as exc:
        print(f'FAIL: {exc}',file=sys.stderr)
        raise SystemExit(1)
