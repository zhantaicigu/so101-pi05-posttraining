#!/usr/bin/env python3
"""Open one episode from an explicit global split with official LeRobot; no hardware."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--split', choices=['train', 'validation', 'test'], required=True)
    p.add_argument('--episode-id', help='Must belong to the requested global split')
    p.add_argument('--frame-index', type=int, default=0)
    a = p.parse_args()
    root = a.dataset_root.resolve()
    with (root/f'manifests/{a.split}.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    by_id = {r['episode_id']: r for r in rows}
    if a.episode_id and a.episode_id not in by_id:
        p.error('Episode does not belong to requested split')
    row = by_id[a.episode_id] if a.episode_id else rows[0]
    episode_root = (root/row['dataset_relative_path']).resolve()
    if not episode_root.is_relative_to(root):
        p.error('Unsafe episode path')
    if not 0 <= a.frame_index < int(row['frames']):
        p.error('Frame index outside episode')
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(repo_id='local/'+row['episode_id'].lower(), root=episode_root,
                        download_videos=False, video_backend='pyav')
    item = ds[a.frame_index]
    if item['task'] != row['task_prompt']:
        raise ValueError('Task differs from global manifest')
    print(json.dumps({'episode_id': row['episode_id'], 'global_split': a.split,
                      'frames': len(ds), 'task': item['task'],
                      'state_shape': list(item['observation.state'].shape),
                      'action_shape': list(item['action'].shape),
                      'top_shape': list(item['observation.images.top'].shape),
                      'wrist_shape': list(item['observation.images.wrist'].shape)}, indent=2))


if __name__ == '__main__':
    main()
