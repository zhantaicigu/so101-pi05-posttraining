#!/usr/bin/env python3
"""Review-only direct policy conversion + single-writer adapter.
No controller startup, serial open, torque/configuration or model call on CLI.
The live I/O owner/supervisor is deliberately not bound until reviewed.
"""
import json,math,time
from relative_target import RelativeTargetLimiter
from dynamic_tracking import DynamicTrackingMonitor, TrackingFault
from policy_contract import validate_contract, live_blockers
from policy_interface import supervised_confirmed
import contextvars
LIMITED_WRITE=contextvars.ContextVar("LIMITED_WRITE",default=None)
from pathlib import Path
NAMES=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
def build_conversion(config):
 validate_contract(config)
 from lerobot.motors import Motor,MotorCalibration,MotorNormMode
 from lerobot.motors.feetech.feetech import FeetechMotorsBus
 raw=json.loads(Path(config['calibration']).read_text())
 motors={n:Motor(i,'sts3215',MotorNormMode.RANGE_0_100 if i==6 else MotorNormMode.DEGREES if config['use_degrees'] else MotorNormMode.RANGE_M100_100) for i,n in enumerate(NAMES,1)}
 calibration={n:MotorCalibration(**raw[n]) for n in NAMES}
 # Constructor only. No bus.connect/configure/disconnect call (disconnect defaults torque off).
 return FeetechMotorsBus(port=config['port'],motors=motors,calibration=calibration)
def readiness(c):
 # Shared technical/units validation remains active at every actual Writer call.
 blocked=live_blockers(c)
 if not supervised_confirmed():blocked.append('START_SUPERVISED_REQUIRED')
 for key in ['max_relative_target','feedback_max_error_ticks','feedback_direction_tolerance_ticks','feedback_tracking_timeout_s','no_progress_timeout_s']:
  if c.get(key) is None:blocked.append(key+' UNKNOWN')
 return blocked
class DirectPolicyWriter:
 """Single Goal writer; each ACK commits only that axis. Any fault latches session."""
 def __init__(self,config,conversion,io):
  self.c=config;self.bus=conversion;self.io=io;self.stopped=False;self.limiter=None
  validate_contract(config)
  self.tracking=DynamicTrackingMonitor(config);self.current_axis=None;self.cycle=None;self.stage='initialization';self.last_ack_time={};self.goal_versions={}
  self.feedback_history=None;self.axis_feedback={};self.tracking_since={};self.progress={};self.last_ack={};self.expected_torque=None
 def _record(self,event):
  if hasattr(self.io,'record_event'):self.io.record_event(event)
 def check_tracking(self,axis_id,target,snapshot):
  if axis_id not in self.last_ack:
   return {'axis_id':axis_id,'tracking_state':'NO_ACK_TARGET'}
  self.tracking.acknowledge(axis_id,target,self.last_ack_time.get(axis_id,snapshot['start']))
  try:
   rec=self.tracking.observe(axis_id,snapshot['position'][axis_id],snapshot['sample_times'][axis_id],
     snapshot['end'],cycle=self.cycle,stage=self.stage)
  except TrackingFault as exc:
   self._record({'event':'tracking_fault',**exc.record})
   raise
  self._record({'event':'tracking_observation',**rec})
  return rec
 def check_progress(self,i,s):
  if i not in self.last_ack:return {'status':'NO_ACK_TARGET'}
  target=self.last_ack[i];pos=s['position'][i];now=s['sample_times'].get(i,s['end']) if 'sample_times' in s else s['end']
  threshold=self.c['no_progress_min_error_ticks'][i-1];epsilon=self.c['no_progress_position_tolerance_ticks'];timeout=self.c['no_progress_timeout_s']
  if not all(math.isfinite(v) and v>0 for v in [threshold,epsilon,timeout]):raise ValueError('INVALID_PROGRESS_CONFIGURATION')
  error=target-pos
  if abs(error)<threshold:
   self.progress.pop(i,None);return {'status':'WITHIN_MONITOR_TOLERANCE','error_ticks':error}
  direction=1 if error>0 else -1;old=self.progress.get(i)
  if old is None or old['direction']!=direction or (pos-old['position'])*direction>=epsilon:
   self.progress[i]={'time':now,'position':pos,'direction':direction};old=self.progress[i]
  age=now-old['time'];rec={'status':'WAITING_FOR_FEEDBACK_PROGRESS','id':i,'error_ticks':error,'no_progress_s':age,'timeout_s':timeout}
  if age>=timeout:
   self._record({**rec,'stage':'fault','reason':'ACK_WITHOUT_PROGRESS'})
   raise RuntimeError('ACK_WITHOUT_PROGRESS ID'+str(i))
  return rec
 def _sample(self,i,s):
  now=s.get('sample_times',{}).get(i,s['end']);pos=s['position'][i];old=self.axis_feedback.get(i)
  velocity=accel=dt=None
  if old:
   dt=now-old['time']
   if dt<=0:raise RuntimeError('FEEDBACK_SAMPLE_DT')
   velocity=(pos-old['position'])/dt
   if old['velocity'] is not None:accel=2*(velocity-old['velocity'])/(dt+old['dt'])
  self.axis_feedback[i]={'time':now,'position':pos,'velocity':velocity,'dt':dt}
  return velocity,accel,dt
 def preview(self,action,feedback=None):
  validate_contract(self.c)
  if len(action)!=6 or not all(math.isfinite(float(v)) for v in action):raise ValueError('INVALID_ACTION')
  if not 0<=action[5]<=100:raise ValueError('GRIPPER_DOMAIN')
  if not self.c['use_degrees'] and any(not -100<=v<=100 for v in action[:5]):raise ValueError('NORMALIZED_DOMAIN')
  ticks=self.bus._unnormalize({i:float(v) for i,v in enumerate(action,1)})
  snap=self.io.snapshot() if feedback is None else feedback
  raw_ticks=ticks.copy();boundary_events=[]
  for i,t in ticks.items():
   if not snap['min'][i]<=t<=snap['max'][i]:
    distance=max(snap['min'][i]-t,t-snap['max'][i],0)
    if self.c.get('relative_target_mode','bounded')=='author_compatible' or self.c.get('boundary_policy')!='SMALL_EXCESS_PROJECT_TO_HARDWARE' or distance>self.c.get('max_boundary_projection_ticks',0):raise ValueError('HARDWARE_RANGE')
    ticks[i]=max(snap['min'][i],min(snap['max'][i],t));boundary_events.append({'id':i,'raw_ticks':t,'feasible_ticks':ticks[i],'excess_ticks':distance})
  return {'converted_ticks':ticks,'raw_converted_ticks':raw_ticks,'boundary_events':boundary_events,'candidate_feedback':snap,'sent':False,'conversion_count':1}
 def submit_legacy(self,*args,**kwargs):
  raise RuntimeError('LEGACY_WRITE_PATH_DISABLED_USE_SUBMIT')
 def submit(self,action,feedback=None):
  if self.stopped:raise RuntimeError('STOP_LATCHED')
  active=tuple(range(1,7)) if self.c.get('selected_axis_id') is None else (self.c['selected_axis_id'],)
  acked_this_cycle=[];attempted_this_cycle=[]
  try:
   if any(type(i) is not int or not 1<=i<=6 for i in active):raise ValueError('INVALID_SELECTED_ID')
   if readiness(self.c):raise RuntimeError('LIVE_BLOCKED '+str(readiness(self.c)))
   conversion_started=time.monotonic()
   checked=self.preview(action,feedback);
   if hasattr(self.io,'record_timing'):self.io.record_timing('action_conversion',conversion_started,time.monotonic())
   goals=checked['converted_ticks'];snap=checked['candidate_feedback']
   if self.expected_torque is not None and any(snap['torque'][i]!=self.expected_torque[i] for i in range(1,7)):
    raise RuntimeError('UNCOMMANDED_TORQUE_CHANGE')
   if self.limiter is None:
    snap=self.io.snapshot()  # Initialization may follow a slow first inference: always refresh.
    self.limiter=RelativeTargetLimiter(self.c,self.bus)
    self.expected_torque=snap['torque'].copy()
    for i in range(1,7):self._sample(i,snap)
    return {'sent':False,'reason':'INITIALIZED_FROM_FEEDBACK','states':self.limiter.state()}
   events=[]
   for i in active:
    self.current_axis=i;self.stage='prewrite_feedback'
    fresh=self.io.read_axis(i,True) if hasattr(self.io,'read_axis') else self.io.snapshot();now=time.monotonic()
    if not 0<=now-fresh['start']<=.2:raise RuntimeError('FEEDBACK_STALE')
    if fresh['torque'][i]!=self.expected_torque[i]:raise RuntimeError('UNCOMMANDED_TORQUE_CHANGE')
    velocity,accel,sample_dt=self._sample(i,fresh)
    monitoring={'id':i,'stage':'prewrite_feedback','time':now,'position':fresh['position'][i],'actual_ticks_s':velocity,'actual_ticks_s2':accel,'sample_dt':sample_dt,
     'observed_speed_exceedance':velocity is not None and abs(velocity)>self.c['feedback_velocity_reference_ticks_s'][i-1],
     'observed_acceleration_exceedance':accel is not None and abs(accel)>self.c['feedback_acceleration_reference_ticks_s2'][i-1]}
    self._record(monitoring)
    # Observed speed/acceleration are diagnostics only, not independent limiters.
    self.stage='prewrite'
    tracking_started=time.monotonic()
    self.check_tracking(i,self.last_ack.get(i,fresh['position'][i]),fresh)
    if hasattr(self.io,'record_timing'):self.io.record_timing('tracking_check',tracking_started,time.monotonic())
    progress=self.check_progress(i,fresh)
    plan=self.limiter.prepare_axis(i,goals[i],fresh['position'][i],now,fresh['min'][i],fresh['max'][i])
    if plan['deferred']:
     event={'id':i,'sent':False,'limiter':plan,'progress':progress};events.append(event);self._record(event);continue
    target=plan['limited_tick']
    if not fresh['min'][i]<=target<=fresh['max'][i]:raise RuntimeError('FRESH_HARDWARE_RANGE')
    encoded=self.bus._encode_sign('Goal_Position',{i:target})[i]
    token=LIMITED_WRITE.set((i,encoded))
    attempted_this_cycle.append(i)
    try:self.io.write_goal(i,encoded)
    finally:LIMITED_WRITE.reset(token)
    self.limiter.commit_axis(i);self.last_ack[i]=target
    self.last_ack_time[i]=time.monotonic();acked_this_cycle.append(i)
    self.goal_versions[i]=self.tracking.acknowledge(i,target,self.last_ack_time[i])
    post=self.io.read_axis(i,False) if hasattr(self.io,'read_axis') else self.io.snapshot()
    if post['end']-post['start']>.2 or post['end']<=fresh['end']:raise RuntimeError('POSTWRITE_FEEDBACK_TIMEOUT')
    torque_change=(fresh['torque'][i],post['torque'][i])
    event={'id':i,'sent':True,'ack_time':self.last_ack_time[i],'goal_version':self.goal_versions[i],'raw_model_ticks':checked['raw_converted_ticks'][i],'boundary_adjusted_ticks':goals[i],'goal_ticks':target,'limiter':plan,'before':fresh,'after':post,'actual_ticks_s':velocity,'actual_ticks_s2':accel,'feedback_sample_dt':sample_dt,'commanded_torque_change':torque_change,'progress':progress}
    events.append(event);self._record(event)
    if torque_change not in [(0,0),(1,1),(0,1)]:raise RuntimeError('UNEXPECTED_COMMANDED_TORQUE_CHANGE')
    self.expected_torque[i]=post['torque'][i]
    # Fallback/mock IO may return all axes: reject uncommanded changes immediately.
    if any(post['torque'][j]!=self.expected_torque[j] for j in post['torque']):raise RuntimeError('UNCOMMANDED_TORQUE_CHANGE')
    self.stage='postwrite'
    tracking_started=time.monotonic()
    self.check_tracking(i,target,post);self.check_progress(i,post)
    if hasattr(self.io,'record_timing'):self.io.record_timing('tracking_check',tracking_started,time.monotonic())
    change=post['position'][i]-fresh['position'][i]
    if abs(change)>self.c['feedback_direction_tolerance_ticks'][i-1] and change*(target-fresh['position'][i])<0:raise RuntimeError('DIRECTION_ERROR')
   after=self.io.snapshot(include_limits=False) if hasattr(self.io,'read_axis') else self.io.snapshot()
   if any(after['torque'][i]!=self.expected_torque[i] for i in range(1,7)):raise RuntimeError('UNCOMMANDED_TORQUE_CHANGE')
   for i in active:self.check_progress(i,after)
   return {'sent':any(e['sent'] for e in events),'action':[float(v) for v in action],'raw_model_ticks':checked['raw_converted_ticks'],'boundary_adjusted_ticks':goals,'goal_events':events,'after':after,'states':self.limiter.state()}
  except Exception as exc:
   self.stopped=True
   self.tracking.stopped=True
   if self.limiter is not None:self.limiter.fault_all()
   self._record({'stage':'fault','reason':str(exc),'time':time.monotonic(),'cycle':self.cycle,'axis_id':self.current_axis,
     'joint_name':NAMES[self.current_axis-1] if self.current_axis in range(1,7) else None,
     'failure_stage':self.stage,
     'acknowledged_axes_this_cycle':acked_this_cycle,'not_acknowledged_axes_this_cycle':[i for i in active if i not in acked_this_cycle],
     'attempted_but_unconfirmed_axes':[i for i in attempted_this_cycle if i not in acked_this_cycle],
     'last_ack':self.last_ack.copy(),'last_ack_time':self.last_ack_time.copy(),'goal_versions':self.goal_versions.copy(),
     'torque_automatically_disabled':False,'remaining_policy_goals_will_not_be_sent':True})
   if self.limiter is not None:self.limiter.fault_all()
   raise
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--review',action='store_true');p.parse_args()
 c=json.loads(Path(__file__).with_name('live_policy_config.json').read_text())
 print(json.dumps({'status':'BLOCKED','blockers':readiness(c),'hardware_opened':False},indent=2))
