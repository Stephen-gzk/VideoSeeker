#!/usr/bin/env python3
"""Offline pre-publication check of source text and serialized data."""
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    'private_storage_path': re.compile(r'/m2v_(?:intern|model)/'),
    'private_service_address': re.compile(r'(?<![\d.])(?:10|11)\.\d{1,3}\.\d{1,3}\.\d{1,3}(?![\d.])'),
    'credential': re.compile(r'\bhf_[A-Za-z0-9]{25,}\b|\bAKIA[A-Z0-9]{16}\b|\bsk-[A-Za-z0-9]{32,}\b'),
    'private_domain': re.compile(r'corp\.kuaishou\.com|[A-Za-z0-9-]+\.txyun'),
}

def main():
    failures = []
    checked = 0
    for current, dirs, files in os.walk(ROOT):
        relative = Path(current).relative_to(ROOT)
        dirs[:] = [d for d in dirs if d not in {'.git', '__pycache__', '.pytest_cache', '.cache', 'outputs', 'models'} and not d.startswith('.venv') and not (relative == Path('data') and d == 'media')]
        for name in files:
            path = Path(current) / name
            if path.is_symlink():
                failures.append((str(path.relative_to(ROOT)), 'symlink'))
                continue
            if path.suffix == '.parquet':
                import pyarrow.parquet as pq
                text = json.dumps(pq.read_table(path).to_pylist(), ensure_ascii=False)
            else:
                try:
                    text = path.read_text()
                except UnicodeDecodeError:
                    continue
            checked += 1
            for label, pattern in PATTERNS.items():
                candidate = text
                if label == 'private_service_address' and path.parent.name == 'requirements':
                    # CUDA package versions can resemble IPv4 addresses.
                    candidate = re.sub(r'(?m)^[A-Za-z0-9_.-]+==[A-Za-z0-9.+!_-]+$', '', text)
                if pattern.search(candidate):
                    failures.append((str(path.relative_to(ROOT)), label))
    print(json.dumps({'checked_files': checked, 'findings': failures}, indent=2))
    return bool(failures)

if __name__ == '__main__':
    sys.exit(main())
