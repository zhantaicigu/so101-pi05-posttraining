#!/usr/bin/env python3
"""Create a machine-local training manifest from a separately downloaded dataset."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['1', '2'], required=True)
    p.add_argument('--dataset-root', type=Path, required=True, help='Directory containing episodes/ID/...')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('Output already exists; choose a new directory')
    groups = {'1': {'A': 'A', 'B': 'B'}, '2': {'recaptured_A': 'recaptured_A', 'recaptured_B': 'recaptured_B'}}
    manifests, results, missing = {}, [], []
    for split in ['train', 'validation', 'test']:
        rows = list(csv.DictReader((ROOT/f'data/model_{a.model}_{split}_manifest.csv').open()))
        manifests[split] = []
        for row in rows:
            episode = (a.dataset_root/'episodes'/row['episode_id']).resolve()
            if not episode.is_dir():
                missing.append(row['episode_id'])
                continue
            data = episode/'data/chunk-000/file-000.parquet'
            if sha(data) != row['data_sha256']:
                raise ValueError('Recording changed: ' + row['episode_id'])
            files = {str(f.relative_to(episode)): sha(f) for f in sorted(episode.rglob('*')) if f.is_file()}
            manifests[split].append({'dataset_instance_id': row['episode_id'], 'episode_index': 0,
                                     'task_id': groups[a.model][row['group']], 'scene_group_id': row['scene_group_id'],
                                     'split': split, 'root': str(episode), 'frames': row['frames'], 'fps': 30,
                                     'task_prompt': row['task_prompt'], 'data_sha256': row['data_sha256']})
            results.append({'id': row['episode_id'], 'root': str(episode), 'files': files})
    if missing:
        p.error(f'Missing {len(missing)} episodes; first: {missing[:5]}. Historical model 1 data is not currently supplied.')
    a.output.mkdir(parents=True)
    for split, rows in manifests.items():
        with (a.output/f'{split}_manifest.csv').open('w') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    shutil.copy2(ROOT/f'models/model_{a.model}_normalization.json', a.output/'norm_stats.json')
    shutil.copy2(ROOT/f'models/model_{a.model}_contract.json', a.output/'model_contract.json')
    (a.output/'technical_results.json').write_text(json.dumps({'results': results}, indent=2) + '\n')
    print(json.dumps({'status': 'PREPARED', 'counts': {s: len(v) for s, v in manifests.items()}}))


if __name__ == '__main__':
    main()
