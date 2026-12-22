"""One-worker author-style Future State, 20/8 schedule and finite boundary waits."""
from concurrent.futures import ThreadPoolExecutor,TimeoutError
import time
import numpy as np

class AuthorChunkManager:
    def __init__(self,predict,config,record=lambda e:None,clock=time.monotonic):
        self.predict,self.c,self.record,self.clock=predict,config,record,clock
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='vla')
        self.current=None;self.future=None;self.index=0;self.predictions=0;self.source=None;self.stopped=False;self.version=0
        self.n=config['n_action_steps'];self.overlap=config['overlap_steps'];self.last=None
    def _launch(self,obs,initial=False):
        if self.stopped:raise RuntimeError('CHUNK_MANAGER_STOPPED')
        if self.future is not None:raise RuntimeError('DUPLICATE_INFERENCE')
        if self.predictions>=self.c['inferences']:return False
        b={'frames':{n:(f.copy(),t) for n,(f,t) in obs['frames'].items()},'policy_state':np.asarray(obs['policy_state'],np.float32).copy(),'source_cycle':obs['source_cycle']}
        if not initial:b['policy_state']=self.current[self.n-1].copy()
        source={'source_cycle':obs['source_cycle'],'frame_times':{n:t for n,(_,t) in b['frames'].items()},'state_kind':'real_initial' if initial else 'future_current_chunk_last','policy_state':b['policy_state'].tolist(),'safety_state_at_capture':list(map(float,obs['policy_state'])),'submitted_at':self.clock()}
        self.predictions+=1
        def work():
            started=self.clock();result=np.asarray(self.predict(b),dtype=np.float32)
            if result.shape!=(50,6) or not np.isfinite(result).all():raise RuntimeError('INVALID_CHUNK')
            return result,{**source,'inference_start':started,'inference_end':self.clock()}
        self.future=self.pool.submit(work);self.record({'event':'inference_submitted','prediction':self.predictions,**source});return True
    def start(self,obs,stop=lambda:False):
        self._launch(obs,True);self._activate(stop)
    def _activate(self,stop):
        if self.future is None:raise StopIteration('INFERENCE_BUDGET_COMPLETE')
        deadline=self.clock()+self.c['chunk_boundary_timeout_s']
        while True:
            if stop():raise RuntimeError('MANUAL_STOP')
            try:chunk,source=self.future.result(timeout=min(.01,max(.0001,deadline-self.clock())));break
            except TimeoutError:
                if self.clock()>=deadline:raise RuntimeError('CHUNK_BOUNDARY_TIMEOUT')
        age=self.clock()-min(source['frame_times'].values())
        if age>self.c['max_chunk_input_age_s']:raise RuntimeError('CHUNK_EXPIRED_BEFORE_ACTIVATION')
        if self.current is not None:
            for i in range(self.overlap):
                w=(i+1)/(self.overlap+1);chunk[i]=self.last*(1-w)+chunk[i]*w
        self.current=chunk;self.source=source;self.future=None;self.index=0;self.version+=1;self.activated_at=self.clock()
        self.record({'event':'chunk_activated','version':self.version,'age_s':age,**source})
    def boundary(self,stop=lambda:False,observation=None):
        if self.index==self.n:
            if self.overlap==0 and self.future is None and observation is not None:self._launch(observation)
            self._activate(stop)
    def check_execution_age(self):
        # Separate activation freshness from finite 20-step playback; no old-chunk looping.
        if self.clock()-min(self.source['frame_times'].values())>self.c['chunk_execution_timeout_s']:raise RuntimeError('CHUNK_EXECUTION_DEADLINE')
    def action(self,obs,allow_prefetch=True):
        if self.stopped:raise RuntimeError('CHUNK_MANAGER_STOPPED')
        if self.index>=self.n:raise RuntimeError('BOUNDARY_NOT_READY')
        self.check_execution_age()
        if allow_prefetch and self.index==self.n-self.overlap and self.future is None:self._launch(obs)
        a=self.current[self.index].copy();self.last=a.copy();step=self.index;self.index+=1
        return a,{'chunk_version':self.version,'chunk_step':step,'source':self.source}
    def close(self):
        self.stopped=True
        if self.future:self.future.cancel()
        self.pool.shutdown(wait=False,cancel_futures=True)
