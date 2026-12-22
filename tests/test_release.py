"""No-hardware checks of public model identity, split isolation and timing guards."""
import ast
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import hashlib
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'control'))


class ReleaseTests(unittest.TestCase):
    def test_public_identity(self):
        versions = json.loads((ROOT/'models/version_mapping.json').read_text())
        self.assertEqual(versions['2']['internal_id'], '3')
        self.assertEqual(versions['1']['internal_id'], '1')

    def test_split_isolation_and_counts(self):
        for model, counts in [('1', [80, 10, 10]), ('2', [79, 5, 5])]:
            ids, groups = [], []
            for split, count in zip(['train', 'validation', 'test'], counts):
                with (ROOT/f'data/model_{model}_{split}_manifest.csv').open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), count)
                self.assertEqual({r['split'] for r in rows}, {split})
                ids.append({r['episode_id'] for r in rows})
                groups.append({r['scene_group_id'] for r in rows})
            for sets in [ids, groups]:
                self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])

    def test_no_negative_sleep_at_cycle_boundary(self):
        tree = ast.parse((ROOT/'control/author_control_loop.py').read_text())
        branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                      and isinstance(n.test, ast.UnaryOp) and isinstance(n.test.operand, ast.Call)
                      and any(isinstance(x, ast.Constant) and x.value == 'busy_wait' for x in n.test.operand.args))
        for elapsed in [.049, .05, .05001, .15]:
            calls = []
            def sleep(value):
                self.assertGreater(value, 0)
                calls.append(value)
            env = {'self': SimpleNamespace(c={'busy_wait': False}, clock=lambda: elapsed),
                   'period': .05, 'start': 0., 'time': SimpleNamespace(sleep=sleep)}
            exec(compile(ast.Module(body=[branch], type_ignores=[]), '<published wait branch>', 'exec'), env)
            self.assertEqual(bool(calls), elapsed < .05)

    def test_stale_chunk_refused(self):
        import numpy as np
        from author_chunk_manager import AuthorChunkManager
        clock = SimpleNamespace(now=0.)
        config = {'n_action_steps': 20, 'overlap_steps': 8, 'inferences': float('inf'),
                  'chunk_boundary_timeout_s': .75, 'max_chunk_input_age_s': .75,
                  'chunk_execution_timeout_s': 2.}
        manager = AuthorChunkManager(lambda _: np.zeros((50, 6)), config, clock=lambda: clock.now)
        try:
            observation = {'frames': {c: (np.zeros((2, 2, 3)), 0.) for c in ['top', 'wrist']},
                           'policy_state': np.zeros(6), 'source_cycle': 0}
            manager.start(observation)
            clock.now = 2.01
            with self.assertRaisesRegex(RuntimeError, 'CHUNK_EXECUTION_DEADLINE'):
                manager.action(observation)
        finally:
            manager.close()

    def test_download_verifier_detects_corruption_and_unsafe_paths(self):
        sys.path.insert(0, str(ROOT/'scripts'))
        from download_dataset import verify
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'sample.txt').write_bytes(b'recorded-data')
            checksum = hashlib.sha256(b'recorded-data').hexdigest()
            (root/'CHECKSUMS.sha256').write_text(checksum+'  sample.txt\n')
            self.assertEqual(verify(root), 1)
            (root/'sample.txt').write_bytes(b'changed-data')
            with self.assertRaisesRegex(ValueError, 'checksum differs'):
                verify(root)
            (root/'CHECKSUMS.sha256').write_text(checksum+'  ../outside.txt\n')
            with self.assertRaisesRegex(ValueError, 'unsafe dataset path'):
                verify(root)


if __name__ == '__main__':
    unittest.main()
