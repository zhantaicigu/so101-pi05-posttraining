#!/usr/bin/env python3
"""Check publication files without opening hardware or loading model parameters."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'.git', '.local', '__pycache__'}
SECRETS = [re.compile(r'gh[pousr]_[A-Za-z0-9]{20,}'),
           re.compile(r'hf_[A-Za-z0-9]{25,}'),
           re.compile(r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----')]


def main():
    checked = 0
    for path in ROOT.rglob('*'):
        if not path.is_file() or any(p in SKIP for p in path.parts) or path.suffix in {'.log', '.pyc'}:
            continue
        if path.stat().st_size > 20*1024*1024:
            raise ValueError('Unexpected large Git file: ' + str(path.relative_to(ROOT)))
        if path.suffix.lower() in {'.mp4', '.npy', '.npz', '.safetensors'}:
            raise ValueError('Weight/video/data file in code release')
        if path.suffix not in {'.png', '.jpg', '.jpeg'}:
            value = path.read_text()
            if re.search(r'/home/(?:iff|[^/\s]+/Wang-VLA)', value):
                raise ValueError('Private workstation path: ' + str(path.relative_to(ROOT)))
            if any(pattern.search(value) for pattern in SECRETS):
                raise ValueError('Potential credential: ' + str(path.relative_to(ROOT)))
            if path.suffix == '.json':
                json.loads(value)
            if path.suffix == '.py':
                compile(value, str(path), 'exec')
        checked += 1
    print(f'PASS: {checked} publication files; JSON, Python, size and basic credential/path checks')


if __name__ == '__main__':
    main()
