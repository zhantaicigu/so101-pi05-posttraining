#!/usr/bin/env python3
"""Supervised LeRobot 0.4.4 collection; default performs configuration checks only."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'capture'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--run', action='store_true')
    args = p.parse_args()
    expanded = os.path.expandvars(args.config.read_text())
    if '${' in expanded:
        p.error('Set all environment variables referenced in config')
    raw = json.loads(expanded)
    import draccus
    from lerobot.scripts import lerobot_record as recorder
    from lerobot.processor.factory import make_default_processors
    from collection_v04_processor import BoundedCollectionAction
    cfg = draccus.decode(recorder.RecordConfig, raw)
    if cfg.robot.max_relative_target is not None or cfg.policy is not None or cfg.teleop is None:
        p.error('Requires supervised teleoperation and disabled driver second clipping')
    output = Path(cfg.dataset.root)
    if output.exists():
        p.error('Output exists; refusing overwrite')
    calibration = json.loads((cfg.robot.calibration_dir/(cfg.robot.id+'.json')).read_text())
    print(json.dumps({'mode': 'RUN_REQUESTED' if args.run else 'CHECK_ONLY', 'output': str(output),
                      'task': cfg.dataset.single_task, 'hardware_opened': False}, indent=2))
    if not args.run:
        return
    if not sys.stdin.isatty():
        p.error('Use a local interactive terminal')
    import scservo_sdk as sdk
    # Same read-only calibration preflight used for the reviewed collection.
    for role, c in [('leader', cfg.teleop), ('follower', cfg.robot)]:
        port = sdk.PortHandler(str(c.port))
        original = port.writePort
        def guarded(data, original=original):
            b = list(data)
            if not (len(b) == 8 and b[:2] == [255, 255] and 1 <= b[2] <= 6 and b[4] == 2):
                raise RuntimeError('Read-only preflight guard')
            return original(data)
        port.writePort = guarded
        try:
            if not port.openPort():
                raise RuntimeError('Cannot open ' + role)
            port.ser.exclusive = True
            packet = sdk.PacketHandler(0)
            values = json.loads((c.calibration_dir/(c.id+'.json')).read_text())
            for item in values.values():
                for address, key in [(31, 'homing_offset'), (9, 'range_min'), (11, 'range_max')]:
                    v, comm, error = packet.read2ByteTxRx(port, item['id'], address)
                    if comm or error:
                        raise RuntimeError('Calibration readback failed: ' + role)
                    if address == 31:
                        v = -(v & 2047) if v & 2048 else v
                    if v != item[key]:
                        raise RuntimeError(f'Calibration mismatch: {role} {key}')
        finally:
            if port.is_open:
                port.closePort()
    if input('Confirm task and workspace; Enter starts supervised recording, q cancels: ').strip().lower() == 'q':
        return
    def processors():
        tele, robot, observation = make_default_processors()
        tele.steps.append(BoundedCollectionAction(calibration))
        return tele, robot, observation
    recorder.make_default_processors = processors
    from collection_keyboard import with_enter
    recorder.init_keyboard_listener = with_enter(recorder.init_keyboard_listener)
    inspect.unwrap(recorder.record)(cfg)


if __name__ == '__main__':
    main()
