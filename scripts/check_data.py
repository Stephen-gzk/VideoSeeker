#!/usr/bin/env python3
"""Check packaged training references without loading a model."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import os
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

def main():
    required = defaultdict(set)
    def add(path):
        path = Path(path)
        assert not path.is_absolute(), 'Data references must be relative'
        required[str(path.parent)].add(path.name)
    with (ROOT / 'data/sft/train.jsonl').open() as handle:
        sft = [json.loads(line) for line in handle if line.strip()]
    assert len(sft) == 2668
    for row in sft:
        for image in row['images']:
            add(image)
    rows = {}
    for split, expected in [('train', 2936), ('val', 64)]:
        rows[split] = pq.read_table(ROOT / f'data/rl/{split}.parquet').to_pylist()
        assert len(rows[split]) == expected
        for row in rows[split]:
            for image in row['images']:
                add(image['image'])
            for video in row['extra_info']['tools_kwargs']['choose_frames']['create_kwargs']['videos']:
                for frame in range(1, video['n_frames'] + 1):
                    add(str(Path(video['frames_dir']) / f'f_{frame:06d}.jpg'))
    def check(item):
        directory, names = item
        available = {entry.name for entry in os.scandir(ROOT / directory) if entry.is_file()}
        missing = names - available
        if missing:
            raise FileNotFoundError(f'{directory}: {len(missing)} missing frames')
        return len(names)
    with ThreadPoolExecutor(max_workers=16) as pool:
        count = sum(pool.map(check, required.items()))
    print(json.dumps({'sft': len(sft), 'rl_train': len(rows['train']), 'rl_val': len(rows['val']), 'referenced_training_frames': count, 'complete': True}))

if __name__ == '__main__':
    main()
