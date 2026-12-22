#!/usr/bin/env python3
"""Resolve local assets for the published SO101 controller; default is read-only preflight."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['1', '2'], required=True)
    p.add_argument('--bundle', type=Path, required=True, help='Run/bundle containing checkpoints/step_000020000 and data/norm_stats.json')
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--port', required=True)
    p.add_argument('--top-camera', required=True)
    p.add_argument('--wrist-camera', required=True)
    p.add_argument('--jax-python', type=Path, required=True)
    p.add_argument('--openpi-source', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--mode', choices=['preflight', 'live'], default='preflight')
    p.add_argument('--check-config', action='store_true', help='Resolve/check only; never open hardware')
    a, extra = p.parse_known_args()
    bundle = a.bundle.resolve()
    for path in [bundle/'checkpoints/step_000020000/manifest.json', bundle/'data/norm_stats.json', a.calibration, a.jax_python, a.tokenizer]:
        if not path.is_file():
            p.error('Required local file missing: ' + str(path))
    if not (a.openpi_source/'src/openpi').is_dir():
        p.error('--openpi-source must contain src/openpi')
    supplied = bundle/'model.json'
    if supplied.exists() and str(json.loads(supplied.read_text())['public_model']) != a.model:
        p.error('Bundle public model does not match --model')
    # Bind runtime statistics to the explicitly selected published model.
    expected = json.loads((ROOT/f'models/model_{a.model}_normalization.json').read_text())
    if json.loads((bundle/'data/norm_stats.json').read_text()) != expected:
        p.error('Normalization differs from selected model; refusing mixed assets')
    c = json.loads((ROOT/f'config/model_{a.model}_20k.json').read_text())
    c.update(model_bundle=str(bundle), checkpoint=str(bundle/'checkpoints/step_000020000'),
             calibration=str(a.calibration.resolve()), port=a.port,
             camera_paths={'top': a.top_camera, 'wrist': a.wrist_camera},
             control_python=sys.executable, jax_python=str(a.jax_python.resolve()),
             openpi_source=str(a.openpi_source.resolve()), tokenizer=str(a.tokenizer.resolve()),
             jax_worker=str(ROOT/'control/posttrain_jax_worker.py'),
             log_dir=str(ROOT/f'.local/experiments/model_{a.model}'))
    job = ROOT/'.local/configs'/str(time.time_ns())
    job.mkdir(parents=True)
    config = job/'config.json'
    config.write_text(json.dumps(c, indent=2))
    command = [sys.executable, str(ROOT/'control/launch_policy.py'), '--config', str(config), '--mode', a.mode]
    if a.check_config:
        command.append('--print-command')
    raise SystemExit(subprocess.call(command + extra))


if __name__ == '__main__':
    main()
