#!/usr/bin/env python3
"""Download 2018–2023 public-source data directly into this project."""
from pathlib import Path
import sys
from urllib.error import URLError
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from checkpoint.sources import acquire

if __name__ == '__main__':
    try:
        manifest=acquire(Path('data/raw'),list(range(2018,2024)))
    except URLError as exc:
        raise SystemExit(f'Direct public-source download failed: {exc}. No other project cache will be used.')
    print(f"Verified {len(manifest['files'])} independently downloaded source tables in data/raw")
