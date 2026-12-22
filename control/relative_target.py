"""Single feedback-relative target cap using LeRobot's official helper.
No velocity, acceleration, cumulative path, target-event integration or smoothing.
"""
import math
from lerobot.robots.utils import ensure_safe_goal_position

NAMES = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')

class RelativeTargetLimiter:
    def __init__(self, config, conversion):
        if config.get('use_degrees') is not True:
            raise ValueError('THIS_CONTROL_SCHEMA_REQUIRES_DEGREES_FOR_ARM')
        self.mode = config.get('relative_target_mode', 'bounded')
        if self.mode not in ('bounded', 'author_compatible'):
            raise ValueError('INVALID_RELATIVE_TARGET_MODE')
        self.bus = conversion
        self.caps = dict(config['max_relative_target'])
        required = {n+'.pos' for n in NAMES}
        if set(self.caps) != required or any(not isinstance(v, (int, float)) or isinstance(v, bool)
                or not math.isfinite(v) or v <= 0 for v in self.caps.values()):
            raise ValueError('INVALID_MAX_RELATIVE_TARGET')
        self.pending = {}
        self.last_sent = {}
        self.stopped = False

    def prepare_axis(self, mid, target, feedback, now, lo, hi):
        if self.stopped:
            raise RuntimeError('TARGET_GATE_LATCHED')
        if type(mid) is not int or not 1 <= mid <= 6:
            raise ValueError('INVALID_AXIS_ID')
        if mid in self.pending:
            raise RuntimeError('UNCOMMITTED_TARGET')
        if not all(math.isfinite(v) for v in (target, feedback, now, lo, hi)):
            raise ValueError('NONFINITE_TARGET')
        if not lo <= target <= hi or not lo <= feedback <= hi:
            raise ValueError('HARDWARE_RANGE')
        name = NAMES[mid-1]+'.pos'
        # Official motor normalization only, NOT the model's MEAN_STD normalizer.
        present_unit = self.bus._normalize({mid: feedback})[mid]
        target_unit = self.bus._normalize({mid: target})[mid]
        if self.mode == 'author_compatible':
            # Identity in ticks: no normalize/unnormalize round-trip or fictitious huge cap.
            q = target
            q_unit = target_unit
            rounded_inward = False
        else:
            capped = ensure_safe_goal_position({name: (target_unit, present_unit)}, {name: self.caps[name]})[name]
            q = self.bus._unnormalize({mid: capped})[mid]
            # Official int() conversion can round one negative-direction tick outward.
            # Round inward only; never exceed the configured step cap.
            endpoint_q = max(min(target, feedback), min(max(target, feedback), q))
            rounded_inward = endpoint_q != q
            q = endpoint_q
            for _ in range(2):
                q_unit = self.bus._normalize({mid: q})[mid]
                if abs(q_unit-present_unit) <= self.caps[name]+1e-9:
                    break
                q += 1 if q < feedback else -1
                rounded_inward = True
            else:
                raise RuntimeError('RELATIVE_TARGET_QUANTIZATION')
            if not lo <= q <= hi:
                raise ValueError('HARDWARE_RANGE')
        proof = {'id': mid, 'requested_ticks': target, 'feedback_ticks': feedback,
                 'limited_tick': int(q), 'relative_limit': self.caps[name] if self.mode == 'bounded' else None,
                 'unit': 'degrees' if mid < 6 else 'percent_0_100',
                 'feedback_unit': present_unit, 'requested_unit': target_unit,
                 'limited_unit': q_unit, 'rounded_inward': rounded_inward,
                 'prepared_at': now, 'min': lo, 'max': hi,
                 'mechanism': 'LEROBOT_MAX_RELATIVE_TARGET' if self.mode == 'bounded' else 'AUTHOR_TARGET_IDENTITY', 'relative_target_mode': self.mode}
        if int(q) == int(feedback):
            return {**proof, 'deferred': True, 'reason': 'AT_FEEDBACK_OR_SUBTICK'}
        if self.last_sent.get(mid) == int(q):
            return {**proof, 'deferred': True, 'reason': 'HOLD_ACK_TARGET_WAIT_FEEDBACK'}
        self.pending[mid] = proof
        return {**proof, 'deferred': False}

    def validate_send_time(self, mid, target, now):
        proof = self.pending.get(mid)
        if self.stopped or proof is None or proof['limited_tick'] != target:
            raise RuntimeError('UNPLANNED_TARGET')
        if not 0 <= now-proof['prepared_at'] <= .2:
            raise RuntimeError('TARGET_PREPARATION_TIMEOUT')
        if not proof['min'] <= target <= proof['max']:
            raise RuntimeError('HARDWARE_RANGE')
        return proof

    def commit_axis(self, mid):
        proof = self.pending.pop(mid)
        self.last_sent[mid] = proof['limited_tick']

    def fault_all(self):
        self.stopped = True
        self.pending.clear()

    def state(self):
        return {i: {'last_ack_target_ticks': self.last_sent.get(i),
                    'pending': i in self.pending, 'faulted': self.stopped,
                    'max_relative_target': self.caps[NAMES[i-1]+'.pos'] if self.mode == 'bounded' else None,
                    'mechanism': 'LEROBOT_MAX_RELATIVE_TARGET' if self.mode == 'bounded' else 'AUTHOR_TARGET_IDENTITY', 'relative_target_mode': self.mode} for i in range(1, 7)}
