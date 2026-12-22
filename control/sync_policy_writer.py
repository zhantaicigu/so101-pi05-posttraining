"""Whole-group bounded writer. No legacy Tracking or NoProgress invocation.
Torque is manually managed and does not participate in admission or fault checks."""
import math
import time
from lerobot.robots.utils import ensure_safe_goal_position
from policy_contract import NAMES
from policy_interface import supervised_confirmed
from sync_transport import IDS,GROUP_GOAL
from joint_range import within_range,excess_ticks,allowed_excess,arm_range_policy
from gripper_limits import gripper_minimum

class SynchronousPolicyWriter:
    def __init__(self,config,conversion,transport,clock=time.monotonic,before_send=lambda:None):
        self.c,self.conv,self.transport,self.clock=config,conversion,transport,clock
        self.before_send=before_send;self.stopped=False;self.last_generation=0;self.sends=0
    def plan(self,action,snapshot):
        now=self.clock()
        if self.c['relative_target_mode']!='bounded':raise ValueError('GROUP_WRITER_REQUIRES_BOUNDED')
        if len(action)!=6 or not all(math.isfinite(float(x)) for x in action):raise ValueError('INVALID_ACTION')
        gripper_input=float(action[5])
        gripper_lo,gripper_hi=self.conv.limits[6]
        minimum=gripper_minimum(self.c,(gripper_lo,gripper_hi))
        if minimum['requested_percent'] and self.conv._normalize({6:minimum['position_ticks']})[6]<minimum['requested_percent']:
            raise ValueError('GRIPPER_MINIMUM_UNIT_DIRECTION_MISMATCH')
        gripper_epsilon=100.0/(gripper_hi-gripper_lo)  # One encoder tick in percentage points.
        if not -gripper_epsilon<=gripper_input<=100:raise ValueError('GRIPPER_DOMAIN')
        gripper_target=max(minimum['requested_percent'],gripper_input)
        for key in ['position','sample_times','min','max','comm','device_error']:
            if set(snapshot.get(key,{}))!=set(IDS):raise ValueError('INCOMPLETE_SIX_AXIS_FEEDBACK')
        if snapshot['generation']<=self.last_generation:raise RuntimeError('REUSED_FEEDBACK_REFUSED')
        for i in IDS:
            p=snapshot['position'][i]
            if not within_range(self.c,i,p,self.conv.limits[i]):raise ValueError('FEEDBACK_RANGE')
            if (snapshot['min'][i],snapshot['max'][i])!=self.conv.limits[i]:raise ValueError('FEEDBACK_LIMIT_MISMATCH')
            if not math.isfinite(snapshot['sample_times'][i]) or not 0<=now-snapshot['sample_times'][i]<=.2:raise RuntimeError('FEEDBACK_STALE')
            if snapshot['comm'][i] or snapshot['device_error'][i]:raise RuntimeError('FEEDBACK_COMM_ERROR')
        decoded=self.conv._decode_sign('Present_Position',snapshot['position'].copy())
        actual=self.conv._normalize(decoded)
        if minimum['effective_percent']>actual[6]+self.c['max_relative_target']['gripper.pos']+1e-9:
            raise ValueError('GRIPPER_MINIMUM_CONFLICTS_WITH_RELATIVE_TARGET: cannot satisfy both closing floor and per-command cap')
        goals={n+'.pos':(gripper_target if i==6 else float(action[i-1]),actual[i]) for i,n in enumerate(NAMES,1)}
        bounded=ensure_safe_goal_position(goals,self.c['max_relative_target'])
        ticks=self.conv._unnormalize({i:bounded[n+'.pos'] for i,n in enumerate(NAMES,1)})
        # LeRobot truncates to integer ticks. Round this floor toward opening,
        # then retain the existing relative displacement checks for every axis.
        ticks[6]=max(ticks[6],minimum['position_ticks'])
        for i,n in enumerate(NAMES,1):
            # Correct only official int rounding outward, not a second displacement cap.
            for _ in range(2):
                u=self.conv._normalize({i:ticks[i]})[i]
                if abs(u-actual[i])<=self.c['max_relative_target'][n+'.pos']+1e-9:break
                ticks[i]+=1 if ticks[i]<decoded[i] else -1
            else:raise RuntimeError('BOUNDED_QUANTIZATION')
            if not within_range(self.c,i,ticks[i],self.conv.limits[i]):
                raise ValueError(f'GROUP_GOAL_HARDWARE_RANGE axis_id={i} joint_name={n} candidate_ticks={ticks[i]} feedback_ticks={decoded[i]} calibrated_range={self.conv.limits[i]} excess_ticks={excess_ticks(ticks[i],self.conv.limits[i])} allowed_excess_ticks={allowed_excess(self.c,i)} policy_action_units={float(action[i-1])} bounded_action_units={bounded[n+".pos"]}')
        if ticks[6]<minimum['position_ticks']:
            raise ValueError('GRIPPER_MINIMUM_CONFLICTS_WITH_RELATIVE_TARGET: cannot satisfy both closing floor and per-command cap')
        encoded=self.conv._encode_sign('Goal_Position',ticks.copy())
        if set(encoded)!=set(IDS):raise ValueError('GROUP_ID_ORDER')
        return {'safety_position_ticks':decoded,'safety_position_units':actual,'model_action':list(map(float,action)),
                'arm_range_policy':arm_range_policy(self.c),'arm_calibration_range_enforced':arm_range_policy(self.c)=='calibrated',
                'gripper_minimum':{**minimum,'applied':gripper_input<minimum['requested_percent'],'sent_target_ticks':ticks[6],'sent_target_percent':self.conv._normalize({6:ticks[6]})[6]},
                'gripper_domain_projection':{'input_percent':gripper_input,'projected_percent':gripper_target,'negative_tolerance_percent':gripper_epsilon,'applied':gripper_input<0},'bounded_action':bounded,'goal_boundary_excess_ticks':{i:excess_ticks(ticks[i],self.conv.limits[i]) for i in IDS},'feedback_boundary_excess_ticks':{i:excess_ticks(decoded[i],self.conv.limits[i]) for i in IDS},'allowed_boundary_excess_ticks':{i:allowed_excess(self.c,i) for i in IDS},'goal_ticks':ticks,'encoded_goals':encoded,'feedback_generation':snapshot['generation']}
    def submit(self,action,snapshot):
        if self.stopped:raise RuntimeError('WRITER_LATCHED')
        try:
            if not supervised_confirmed():raise RuntimeError('START_SUPERVISED_REQUIRED')
            conversion_start=self.clock();plan=self.plan(action,snapshot);conversion_s=self.clock()-conversion_start;self.before_send()
            # Recheck every axis age just before the single whole-group transfer.
            if any(not 0<=self.clock()-t<=.2 for t in snapshot['sample_times'].values()):raise RuntimeError('FEEDBACK_STALE_BEFORE_GROUP_SEND')
            token=GROUP_GOAL.set(tuple(plan['encoded_goals'][i] for i in IDS))
            write_start=self.clock()
            try:result=self.transport.write_group(plan['encoded_goals'])
            finally:GROUP_GOAL.reset(token)
            self.last_generation=snapshot['generation'];self.sends+=1
            return {**plan,'action_conversion_s':conversion_s,'group_write_s':self.clock()-write_start,'sent':True,'group_send_result':result,'axis_ACKs':None,'execution_confirmed':False}
        except Exception:
            self.stopped=True
            if hasattr(self.transport,'stopped'):self.transport.stopped=True
            raise
