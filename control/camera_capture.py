"""Bounded camera-only capture subprocesses. No model, serial or motor imports.
BGR bytes and monotonic read-completion timestamps are preserved without JPEG re-encoding.
"""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

HEADER = struct.Struct('<dI')
HEIGHT, WIDTH = 480, 640
FRAME_BYTES = HEIGHT * WIDTH * 3

def _read_exact(stream, count):
    parts = bytearray()
    while len(parts) < count:
        part = stream.read(count-len(parts))
        if not part:
            raise EOFError('capture stream closed')
        parts.extend(part)
    return bytes(parts)

class CameraCapture:
    def __init__(self, paths, log_dir, on_frame, on_error):
        self.paths, self.log_dir = paths, Path(log_dir)
        self.on_frame, self.on_error = on_frame, on_error
        self.processes, self.threads, self.logs = [], [], []
        self.closing = False
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def start(self):
        if set(self.paths) != {'top', 'wrist'}:
            raise ValueError('CAMERA_PATHS_REQUIRE_TOP_AND_WRIST')
        resolved = [Path(p).resolve() for p in self.paths.values()]
        if len(set(resolved)) != 2 or not all(p.exists() for p in resolved):
            raise RuntimeError('CAMERA_DEVICE_MISSING_OR_DUPLICATED '+str(self.paths))
        try:
            for name, path in self.paths.items():
                holders = subprocess.run(['fuser', str(Path(path).resolve())], capture_output=True, text=True)
                if holders.stdout.strip():
                    raise RuntimeError('CAMERA_IN_USE '+name+' PIDs='+holders.stdout.strip())
                if holders.returncode not in (0, 1):
                    raise RuntimeError('CAMERA_OCCUPANCY_CHECK_FAILED '+name)
                log = (self.log_dir/(name+'_capture.log')).open('wb')
                self.logs.append(log)
                proc = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                        '--worker', '--name', name, '--device', path], stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE, stderr=log, bufsize=0, start_new_session=True)
                self.processes.append(proc)
                thread = threading.Thread(target=self._pump, args=(name, proc), daemon=True)
                thread.start(); self.threads.append(thread)
        except Exception:
            self.close()
            raise

    def _pump(self, name, proc):
        try:
            while not self.closing:
                stamp, length = HEADER.unpack(_read_exact(proc.stdout, HEADER.size))
                if length != FRAME_BYTES or not np.isfinite(stamp):
                    raise RuntimeError('INVALID_CAMERA_PACKET')
                frame = np.frombuffer(_read_exact(proc.stdout, length), dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
                if not self.closing:
                    self.on_frame(name, frame, stamp)
        except Exception as exc:
            if not self.closing:
                self.on_error('CAMERA_CAPTURE_FAILED '+name+': '+str(exc)+'; see '+str(self.log_dir/(name+'_capture.log')))

    def close(self):
        self.closing = True
        for proc in self.processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in self.processes:
            try:
                proc.wait(timeout=1.)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait(timeout=1.)
        for thread in self.threads:
            thread.join(timeout=1.)
        for proc in self.processes:
            if proc.stdout:
                proc.stdout.close()
        for log in self.logs:
            log.close()


def worker(name, device):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            raise RuntimeError('CAMERA_OPEN_FAILED '+name+' '+device)
        for prop, value in [(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')),
                            (cv2.CAP_PROP_FRAME_WIDTH, WIDTH), (cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT),
                            (cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_BUFFERSIZE, 1)]:
            cap.set(prop, value)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        import json
        print(json.dumps({'camera': name, 'device': device, 'width': cap.get(3), 'height': cap.get(4),
                         'reported_fps': cap.get(5), 'fourcc': ''.join(chr((fourcc >> (8*i)) & 255) for i in range(4))}), file=sys.stderr, flush=True)
        if ''.join(chr((fourcc >> (8*i)) & 255) for i in range(4)) != 'MJPG' or cap.get(3)!=WIDTH or cap.get(4)!=HEIGHT:
            raise RuntimeError('CAMERA_NEGOTIATION_REJECTED: requires MJPG 640x480 (30FPS requested; negotiated FPS reported)')
        while True:
            capture_started = time.monotonic()
            ok, frame = cap.read(); stamp = time.monotonic()
            print(json.dumps({'metric':'camera_capture','camera':name,'start':capture_started,'end':stamp,'seconds':stamp-capture_started,'meaning':'host cap.read wall time; not exposure timestamp'}),file=sys.stderr,flush=True)
            if not ok or frame is None or frame.shape != (HEIGHT, WIDTH, 3) or frame.dtype != np.uint8:
                raise RuntimeError('CAMERA_FRAME_INVALID '+name)
            payload = frame.tobytes()
            sys.stdout.buffer.write(HEADER.pack(stamp, len(payload)))
            sys.stdout.buffer.write(payload)
            sys.stdout.buffer.flush()
    finally:
        cap.release()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--worker', action='store_true')
    parser.add_argument('--name', required=True); parser.add_argument('--device', required=True)
    args = parser.parse_args()
    if not args.worker:
        parser.error('internal camera worker only')
    worker(args.name, args.device)
