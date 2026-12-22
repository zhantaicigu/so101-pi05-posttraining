#!/usr/bin/env python3
"""Download and verify one explicitly selected public SO101 inference bundle."""
import argparse
import json
from pathlib import Path
from download_dataset import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['1', '2'], required=True)
    parser.add_argument('--revision', default='v1.0', help='Use a published immutable commit to pin exact bytes')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    repo = f'zhuantai/so101-pi05-model-{args.model}-20k'
    if not args.verify_only:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=repo, repo_type='model', revision=args.revision, local_dir=args.output)
    count = verify(args.output)
    metadata = json.loads((args.output/'model.json').read_text())
    if str(metadata['public_model']) != args.model or metadata['step'] != 20000:
        raise ValueError('Downloaded model identity differs from requested model')
    if metadata.get('repo_id') != repo:
        raise ValueError('Downloaded bundle repository differs')
    print(f'PASS: model {args.model}, 20k, {count} checksummed files. Bundle: {args.output}')


if __name__ == '__main__':
    main()
