#!/usr/bin/env python3
"""Export only the 51 FP32 parameter arrays; never copy optimizer state."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['1', '2'], required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    source = json.loads((a.checkpoint/'manifest.json').read_text())
    records = [r for r in source['arrays'] if r['path'].startswith("['params']")]
    step = int(a.checkpoint.name.removeprefix('step_'))
    if step != 20000 or len(records) != 51:
        p.error('Expected audited 20k checkpoint with 51 parameter arrays')
    expected_model = json.loads((ROOT/f'models/model_{a.model}_training.json').read_text())
    if source['metadata']['config']['data_fingerprint'] != expected_model['data_fingerprint']:
        p.error('Checkpoint data fingerprint differs from selected model')
    if a.output.exists():
        p.error('Output already exists')
    import numpy as np
    a.output.mkdir(parents=True)
    target = a.output/'checkpoints/step_000020000'
    target.mkdir(parents=True)
    count = 0
    for record in records:
        array = np.load(a.checkpoint/record['file'], mmap_mode='r', allow_pickle=False)
        try:
            if list(array.shape) != record['shape'] or str(array.dtype) != 'float32':
                raise ValueError('Invalid array shape/type')
            digest = hashlib.sha256()
            flat = array.reshape(-1)
            for i in range(0, flat.size, 8*1024*1024):
                part = flat[i:i+8*1024*1024]
                if not np.isfinite(part).all():
                    raise ValueError('Non-finite parameters')
                digest.update(memoryview(part).cast('B'))
            if digest.hexdigest() != record['sha256']:
                raise ValueError('Checkpoint checksum mismatch')
            count += array.size
            del flat, part
        finally:
            array._mmap.close()
        shutil.copy2(a.checkpoint/record['file'], target/record['file'])
    if count != 3353433872:
        raise ValueError('Parameter count differs from audited model')
    (target/'manifest.json').write_text(json.dumps({'format': source['format'], 'metadata': {'public_model': a.model, 'step': 20000}, 'arrays': records}, indent=2))
    (a.output/'data').mkdir()
    shutil.copy2(ROOT/f'models/model_{a.model}_normalization.json', a.output/'data/norm_stats.json')
    (a.output/'model.json').write_text(json.dumps({'public_model': a.model, 'step': 20000, 'parameter_count': count, 'format': 'streamed-npy-pytree-v1-inference-only'}))
    print('Exported inference-only bundle:', a.output)


if __name__ == '__main__':
    main()
