"""Bounded dynamic convergence monitoring; thresholds derived from existing policy.
These software defaults are NOT mechanically validated. No actuator operations.
"""
from collections import deque
import math

class TrackingFault(RuntimeError):
    def __init__(self, record):
        self.record = record
        super().__init__('TRACKING_ERROR '+record['joint_name']+' '+record['failure'])

class DynamicTrackingMonitor:
    def __init__(self, config):
        self.c = config
        self.axes = {}
        self.stopped = False

    def acknowledge(self, axis, goal, ack_time):
        if self.stopped:
            raise RuntimeError('TRACKING_LATCHED')
        if type(axis) is not int or not 1<=axis<=6 or not all(math.isfinite(float(v)) for v in (goal,ack_time)):
            self.stopped=True;raise ValueError('INVALID_TRACKING_ACK')
        a = self.axes.setdefault(axis, {'version':0, 'points':deque(), 'since':None})
        if a.get('goal') != goal:
            if a['points'] and 'goal' in a and (a['goal']-a['points'][-1][2])*(goal-a['points'][-1][2])<0:
                # A requested direction reversal invalidates old trend samples, not the episode deadline.
                a['points'].clear()
            a['version'] += 1
            a['goal_changed_at'] = ack_time
        a.update(goal=goal, ack_time=ack_time)
        return a['version']

    def observe(self, axis, position, sample_time, observed_at, *, cycle=None, stage='feedback'):
        if self.stopped:
            raise RuntimeError('TRACKING_LATCHED')
        if not all(math.isfinite(float(v)) for v in (position,sample_time,observed_at)):
            self.stopped=True;raise RuntimeError('INVALID_TRACKING_FEEDBACK')
        if not 0 <= observed_at-sample_time <= .2:
            self.stopped=True;raise RuntimeError('FEEDBACK_STALE')
        a=self.axes.get(axis)
        if not a or 'goal' not in a:
            return {'axis_id':axis, 'tracking_state':'NO_ACK_TARGET'}
        base=float(self.c['feedback_tracking_timeout_s'])
        hard=base+float(self.c['no_progress_timeout_s'])
        if not math.isfinite(base) or base<=0 or not math.isfinite(hard) or hard<=base:
            raise ValueError('INVALID_TRACKING_TIMEOUT')
        threshold=self.c['feedback_max_error_ticks'][axis-1]
        noise=max(self.c['no_progress_position_tolerance_ticks'], self.c['feedback_direction_tolerance_ticks'][axis-1])
        error=abs(a['goal']-position)
        if a['points'] and sample_time<a['points'][-1][0]:
            self.stopped=True;raise RuntimeError('FEEDBACK_TIME_REVERSED')
        if not a['points'] or sample_time>a['points'][-1][0]:
            a['points'].append((sample_time,a['goal'],position,error,a['version']))
        # Keep one point at/before the window boundary, rather than truncating its duration.
        while len(a['points'])>2 and a['points'][1][0]<=sample_time-base:
            a['points'].popleft()
        first=a['points'][0];dt=sample_time-first[0]
        directed=(position-first[2])*(1 if first[1]>=first[2] else -1)
        drop=first[3]-error
        goal_speed=(a['goal']-first[1])/dt if dt else None
        actual_speed=(position-first[2])/dt if dt else None
        stable=sample_time-a['goal_changed_at']>=base
        if error<=threshold:
            if a['since'] is None:
                a['points'].clear();state='WITHIN_TOLERANCE'
            else:
                if a.get('inside_since') is None:a['inside_since']=sample_time
                if sample_time-a['inside_since']>=base:
                    a['since']=None;a['points'].clear();state='WITHIN_TOLERANCE'
                else:state='WITHIN_TOLERANCE_PENDING'
            # A single noisy crossing of the old threshold cannot erase an active episode.
        else:
            a['inside_since']=None
            if a['since'] is None:a['since']=sample_time
            state='STATIC_SETTLING' if stable else 'DYNAMIC_TRACKING'
        duration=sample_time-a['since'] if a['since'] is not None else 0.
        rec={'axis_id':axis,'joint_name':self.c['axis_order'][axis-1],'cycle':cycle,'stage':stage,
             'goal_version':a['version'],'last_ack_goal':a['goal'],'last_ack_time':a['ack_time'],
             'actual_position':position,'tracking_error':a['goal']-position,'tracking_threshold':threshold,
             'tracking_since':a['since'],'tracking_duration':duration,'position_sample_time':sample_time,
             'feedback_age':observed_at-sample_time,'error_trend':drop/dt if dt else None,
             'progress_window':{'duration_s':dt,'directed_position_ticks':directed,'error_drop_ticks':drop,
                                'noise_floor_ticks':noise,'goal_ticks_s':goal_speed,'actual_ticks_s':actual_speed},
             'tracking_state':state,'hard_convergence_limit_s':hard,'failure':None}
        failure=None
        if error>threshold:
            # Existing direction tolerance is also enforced immediately after each write by Writer.
            if dt>=base and directed < -noise:failure='REVERSE_MOTION'
            elif dt>=base and drop < -threshold:failure='SEVERE_ERROR_GROWTH'
            elif stable and duration>=base:failure='STATIC_ARRIVAL_TIMEOUT'
            elif duration>=hard:failure='BOUNDED_CONVERGENCE_EXHAUSTED'
            elif duration>=base:
                if dt<base:
                    rec['tracking_state']='DYNAMIC_WINDOW_WARMUP'
                elif directed>noise and drop>noise:
                    rec['tracking_state']='DYNAMIC_CONVERGING_GRACE'
                else:failure='NO_EFFECTIVE_CONVERGENCE'
        if failure:
            rec['failure']=failure;self.stopped=True
            raise TrackingFault(rec)
        return rec
