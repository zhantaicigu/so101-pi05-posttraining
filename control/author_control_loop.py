"""Hardware-independent loop; dependencies are injected for CPU/FakeSDK tests."""
import time
from itertools import count
from run_policy import chunk_runtime_config
import numpy as np
from author_chunk_manager import AuthorChunkManager
from sync_policy_writer import SynchronousPolicyWriter

class AuthorControlLoop:
    def __init__(self,c,conversion,transport,predict,capture,stop,record,live,clock=time.monotonic):
        self.c,self.conv,self.bus,self.capture,self.stop,self.record,self.live,self.clock=c,conversion,transport,capture,stop,record,live,clock
        self.manager=AuthorChunkManager(predict,chunk_runtime_config(c),record,clock);self.rows=[];self.cycle=-1
        self.writer=SynchronousPolicyWriter(c,conversion,transport,clock,self.before_send)
    def check_stop(self):
        if self.stop():raise RuntimeError('MANUAL_STOP')
    def observation(self,s):
        t=self.clock();frames=self.capture();camera_s=self.clock()-t;state_start=self.clock()
        if set(frames)!={'top','wrist'}:raise RuntimeError('INCOMPLETE_CAMERAS')
        if any(not 0<=self.clock()-v[1]<=.2 for v in frames.values()):raise RuntimeError('CAMERA_FEEDBACK_STALE')
        state=self.conv._normalize(self.conv._decode_sign('Present_Position',s['position'].copy()))
        self.last_observation_metrics={'camera_copy_s':camera_s,'state_s':self.clock()-state_start}
        return {'policy_state':np.asarray([state[i] for i in range(1,7)],np.float32),'frames':frames,'source_cycle':self.cycle},self.clock()-t
    def before_send(self):
        self.check_stop();self.manager.check_execution_age()
        if self.clock()-self.cycle_start>self.c['max_control_cycle_s']:raise RuntimeError('CONTROL_CYCLE_ABNORMAL_TIMEOUT')
    def run(self):
        self.check_stop();s=self.bus.snapshot();obs,_=self.observation(s)
        try:self.manager.start(obs,self.stop)
        except BaseException:
            self.manager.close();raise
        budget=None if self.live else self.c.get('preflight_cycles',1)
        try:
            for cycle in (count() if self.live else range(budget)):
                self.cycle=cycle;self.check_stop();start=self.clock()
                # Boundary waiting has its own finite budget, before fresh safety feedback.
                t=self.clock();s=None;read=0.;boundary_obs=None
                if self.manager.index==self.manager.n and self.manager.overlap==0:
                    rt=self.clock();s=self.bus.snapshot();read=self.clock()-rt
                    boundary_obs,_=self.observation(s)
                try:self.manager.boundary(self.stop,boundary_obs)
                except StopIteration as exc:raise RuntimeError('UNEXPECTED_CHUNK_UNAVAILABLE') from exc
                boundary=self.clock()-t;self.cycle_start=self.clock()
                if s is None:
                    t=self.clock();s=self.bus.snapshot();read=self.clock()-t
                obs,state_s=self.observation(s)
                t=self.clock();action,chunk=self.manager.action(obs,allow_prefetch=(self.live or cycle+self.manager.n-self.manager.index<budget));fusion=self.clock()-t
                self.before_send();t=self.clock()
                if self.live:result=self.writer.submit(action,s)
                else:result={**self.writer.plan(action,s),'sent':False,'axis_ACKs':None};self.writer.last_generation=s['generation']
                write=self.clock()-t;work_end=self.clock();period=1/self.c['control_hz']
                while self.clock()-start<period:
                    self.check_stop()
                    if not self.c.get('busy_wait',True):
                        remaining=period-(self.clock()-start)
                        if remaining>0:time.sleep(min(.001,remaining))
                end=self.clock();row={'cycle':cycle,'start':start,'end':end,'total_cycle_s':end-start,'work_s':work_end-start,'overrun':work_end-start>period,'boundary_wait_s':boundary,'feedback_read_s':read,'camera_copy_and_state_s':state_s,**self.last_observation_metrics,'chunk_fusion_s':fusion,'bounded_conversion_and_group_write_s':write,'safety_feedback':s,'chunk':chunk,'writer':result}
                self.rows.append(row);self.record({'event':'control_cycle',**row});row['record_finished']=self.clock()
            return self.metrics()
        except BaseException:
            self.writer.stopped=True;self.bus.stopped=True;raise
        finally:self.manager.close()
    def metrics(self):
        durations=[self.rows[i+1]['start']-r['start'] if i+1<len(self.rows) else r.get('record_finished',r['end'])-r['start'] for i,r in enumerate(self.rows)]
        return {'cycle_periods_s':durations,'period_measurement':'start-to-next-start; final cycle ends after logging, includes synchronous logging overhead','tracking_check_status':'DISABLED_AUTHOR_FLOW','tracking_check_s':0.,'no_progress_status':'DISABLED_AUTHOR_FLOW','goal_ack_status':'NOT_PROVIDED_BY_BROADCAST','prediction_count':self.manager.predictions,'prediction_budget':None,'control_cycle_budget':None if self.live else self.c.get('preflight_cycles',1),'run_duration_policy':'UNTIL_MANUAL_STOP_OR_FAULT' if self.live else 'READ_ONLY_PREFLIGHT','cycles':len(self.rows),'goal_group_sends':self.writer.sends,'axis_ACKs':None,'actual_hardware_execution_proven':False,'target_hz':self.c['control_hz'],'mean_hz':len(durations)/sum(durations) if durations else None,'mean_cycle_s':float(np.mean(durations)) if durations else None,'P50_s':float(np.percentile(durations,50)) if durations else None,'P95_s':float(np.percentile(durations,95)) if durations else None,'P99_s':float(np.percentile(durations,99)) if durations else None,'overruns':sum(r['overrun'] for r in self.rows),'overrun_definition':'work before busy wait exceeds target; actual period excess separately includes logging and nanosecond overshoot','actual_period_overruns':sum(v>1/self.c['control_hz'] for v in durations),'control_period_s':1/self.c['control_hz'],'abnormal_cycle_timeout_s':self.c['max_control_cycle_s']}
