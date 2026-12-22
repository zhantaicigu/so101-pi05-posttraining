#!/usr/bin/env python3
"""Download the separate dataset release and verify its complete checksum list."""
import argparse
import hashlib
from pathlib import Path


def verify(root):
    root = Path(root).resolve()
    entries = (root/'CHECKSUMS.sha256').read_text().splitlines()
    count = 0
    for line in entries:
        expected, relative = line.split('  ', 1)
        path = (root/relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Missing or unsafe dataset path: ' + relative)
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(2**20), b''):
                h.update(block)
        if h.hexdigest() != expected:
            raise ValueError('Dataset checksum differs: ' + relative)
        count += 1
    if not count:
        raise ValueError('Empty checksum list')
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-id', help='Hugging Face owner/dataset')
    p.add_argument('--revision', default='main', help='Prefer a published immutable commit for reproducibility')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--verify-only', action='store_true')
    a = p.parse_args()
    if not a.verify_only:
        if not a.repo_id:
            p.error('--repo-id is required to download')
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=a.repo_id, repo_type='dataset', revision=a.revision, local_dir=a.output)
    count = verify(a.output)
    print(f'PASS: {count} downloaded files verified in {a.output}')


if __name__ == '__main__':
    main()
