"""Async real-observation chunks with explicit activation and execution deadlines."""
from concurrent.futures import ThreadPoolExecutor
import math
import time
import numpy as np
from action_blender import blend_boundary

class ActionChunkManager:
    def __init__(self,predict,n_action_steps=20,overlap_steps=8,max_predictions=None,
                 playback_hz=None,max_input_age_s=.75,clock=time.monotonic,timing=None):
        if not 1<=n_action_steps<=50 or not 0<=overlap_steps<n_action_steps:raise ValueError('INVALID_CHUNK_CONFIGURATION')
        if playback_hz is not None and (not math.isfinite(playback_hz) or playback_hz<=0):raise ValueError('INVALID_PLAYBACK_HZ')
        if not math.isfinite(max_input_age_s) or max_input_age_s<=0:raise ValueError('INVALID_CHUNK_INPUT_AGE')
        self.predict,self.n,self.overlap=predict,n_action_steps,overlap_steps
        self.max_predictions,self.submitted=max_predictions,0
        self.playback_hz,self.max_input_age_s,self.clock=playback_hz,max_input_age_s,clock
        self.timing=timing;self.pool=ThreadPoolExecutor(max_workers=1)
        self.current=self.pending=None;self.index=0;self.last_action=None
        self.switches=[];self.launches=[];self.faulted=False;self.active_metadata={}
        self.inference_estimate=0.;self.cycle_estimate=1/playback_hz if playback_hz else 0.;self.last_step_time=None

    def _predict(self, observation):
        started=self.clock();chunk=np.asarray(self.predict(observation,None));finished=self.clock()
        if chunk.shape!=(50,6) or not np.isfinite(chunk).all():raise RuntimeError('INVALID_CHUNK')
        return {'chunk':chunk,'source_time':observation.get('observed_at',started),
                'source_cycle':observation.get('cycle'),'started':started,'finished':finished,
                'image_times':{n:v[1] for n,v in observation.get('frames',{}).items()},
                'state_sample_times':observation.get('feedback',{}).get('sample_times',{}),
                'inference_s':finished-started}

    def _activate(self,result,reason):
        now=self.clock();age=now-result['source_time']
        if not 0<=age<=self.max_input_age_s:raise RuntimeError('CHUNK_INPUT_STALE')
        if self.current is not None and result['source_time']<=self.active_metadata['source_time']:
            raise RuntimeError('NEW_CHUNK_NOT_FROM_NEW_OBSERVATION')
        skipped=int(math.floor(age*self.playback_hz)) if self.playback_hz else 0
        if skipped+self.n>50:raise RuntimeError('CHUNK_HORIZON_EXHAUSTED')
        aligned=result['chunk'][skipped:].copy()
        self.inference_estimate=max(result['inference_s'],self.inference_estimate*.8)
        metadata={'activation_time':now,'activation_input_age_s':age,'input_age_s':age,
                  'skipped_playback_steps':skipped,'source_cycle':result['source_cycle'],'source_time':result['source_time'],
                  'image_times':result['image_times'],'state_sample_times':result['state_sample_times'],
                  'inference_started':result['started'],'inference_completed':result['finished'],
                  'inference_s':result['inference_s'],'playback_hz':self.playback_hz,'activation_reason':reason}
        if self.last_action is not None:
            start=self.clock();before=aligned.copy();aligned=blend_boundary(self.last_action,aligned,self.overlap)
            if self.timing:self.timing.record('chunk_fusion',start,self.clock())
            self.switches.append({**metadata,'before':before.tolist(),'after':aligned.tolist(),
                                  'before_jump':(before[0]-self.last_action).tolist(),'after_jump':(aligned[0]-self.last_action).tolist()})
        self.current=aligned;self.active_metadata=metadata;self.index=0

    def step(self, observation):
        if self.faulted:raise RuntimeError('CHUNK_FAULT_LATCHED')
        try:return self._step(observation)
        except Exception:self.faulted=True;raise

    def _step(self, observation):
        now=self.clock()
        if self.last_step_time is not None:self.cycle_estimate=max(now-self.last_step_time,1/self.playback_hz if self.playback_hz else 0.)
        self.last_step_time=now
        if self.pending is not None and self.pending.done():self.pending.result()
        if self.current is None:
            self.submitted+=1;self._activate(self._predict(observation),'initial')
        else:
            age=now-self.active_metadata['source_time']
            if age>self.max_input_age_s or self.index>=self.n:
                if self.pending is None or not self.pending.done():
                    raise RuntimeError('CHUNK_EXECUTION_STALE' if age>self.max_input_age_s else 'CHUNK_DEADLINE_MISSED')
                self._activate(self.pending.result(),'observation_expiry' if age>self.max_input_age_s else 'chunk_boundary')
                self.pending=None
        now=self.clock();age=now-self.active_metadata['source_time']
        if not 0<=age<=self.max_input_age_s:raise RuntimeError('CHUNK_EXECUTION_STALE')
        # Normal author trigger is exactly n-overlap; expiry may require a documented earlier replan.
        normal=(self.overlap>0 and self.index>=self.n-self.overlap)
        expiry=age+self.inference_estimate+self.cycle_estimate>=self.max_input_age_s
        budget=self.max_predictions is None or self.submitted<self.max_predictions
        new_source=observation.get('observed_at',-math.inf)>self.active_metadata['source_time']
        if self.pending is None and budget and new_source and (normal or expiry or (self.overlap==0 and self.index>=self.n-1)):
            self.pending=self.pool.submit(self._predict,observation);self.submitted+=1
            self.launches.append({'time':now,'at_index':self.index,'source_cycle':observation.get('cycle'),
                                  'source_time':observation.get('observed_at'),'reason':'observation_expiry' if expiry else 'overlap',
                                  'execution_input_age_s':age})
        i=self.index;action=self.current[i].copy();self.index+=1;self.last_action=action.copy()
        self.active_metadata.update(consumption_time=self.clock(),execution_input_age_s=age,
                                    executed_original_index=self.active_metadata['skipped_playback_steps']+i,
                                    consumption_index=i)
        return action,i

    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)
