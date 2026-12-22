"""Isolated OpenPI posttraining worker; retains the formal SO101 hardware guards."""
import json, os, select, subprocess, time, uuid
from pathlib import Path
import cv2
import numpy as np

class PolicyRuntime:
    def __init__(self,config):
        self.c=config;self.last_raw=None;self.last_metrics={};self.sequence=0;self.proc=None
        worker=Path(config['jax_worker']).resolve();root=worker.parent
        self.config_protocol=config.get('jax_worker_protocol')=='config_v1'
        self.directory=(Path(config['run_directory'])/'jax') if self.config_protocol else root/'ipc'/uuid.uuid4().hex
        self.directory.mkdir(parents=True,exist_ok=False)
        self.stderr=(self.directory/'worker.stderr.log').open('w')
        try:
            command=[config['jax_python'],'-u',str(worker),'--serve']
            if self.config_protocol:
                worker_config=self.directory/'worker_config.json'
                worker_config.write_text(json.dumps({**config,'jax_ipc_directory':str(self.directory.resolve())},indent=2))
                command+=['--config',str(worker_config)]
            self.proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,text=True,bufsize=1,env={**os.environ,'XLA_PYTHON_CLIENT_PREALLOCATE':'false'})
            self.ready=self._receive(180.)
            if self.ready.get('status')!='READY':raise RuntimeError('JAX_WORKER_NOT_READY '+str(self.ready))
            r=self.ready['report']
            if r['task']!=config['task_instruction'] or Path(r['checkpoint']['checkpoint'])!=Path(config['checkpoint']):raise ValueError('JAX_MODEL_OR_TASK_MISMATCH')
            if r['fm_steps']!=config['flow_matching_steps'] or r['dtype']!='float32':raise ValueError('JAX_PRECISION_OR_FM_MISMATCH')
            if not self.config_protocol and config['compile_warmup_iterations']!=len(r['warmup_seconds']):raise ValueError('JAX_WARMUP_COUNT_MISMATCH')
        except BaseException:
            self.close();raise

    def _receive(self,timeout):
        if not select.select([self.proc.stdout],[],[],timeout)[0]:raise TimeoutError('JAX_WORKER_RESPONSE_TIMEOUT')
        line=self.proc.stdout.readline()
        if not line:raise RuntimeError('JAX_WORKER_EXITED; see '+str(self.directory/'worker.stderr.log'))
        return json.loads(line)

    def warmup(self,observation):
        if self.config_protocol:
            times=[]
            for _ in range(self.c['compile_warmup_iterations']):
                started=time.monotonic();self.predict(observation);times.append(time.monotonic()-started)
            return {'iterations':len(times),'wall_seconds':times,'compiled':True,'backend':'JAX','report':self.ready['report'],'state_kind':'synthetic zero state for compile only; actual feedback used for control','worker_log':str(self.directory/'worker.stderr.log')}
        # The worker warms up on actual hardware feedback and both captured RGB images.
        # The legacy entry's synthetic zero-state observation is intentionally unused.
        return {'iterations':3,'wall_seconds':self.ready['report']['warmup_seconds'],'compiled':True,'backend':'JAX','report':self.ready['report'],'worker_log':str(self.directory/'worker.stderr.log')}

    def predict(self,observation,noise=None):
        if noise is not None:raise ValueError('EXTERNAL_NOISE_UNSUPPORTED')
        started=time.monotonic();state=np.asarray(observation['policy_state'],np.float32)
        if state.shape!=(6,) or not np.isfinite(state).all():raise ValueError('INVALID_STATE')
        frames={}
        for name in ('top','wrist'):
            frame=observation['frames'][name][0]
            if frame.shape!=(480,640,3) or frame.dtype!=np.uint8:raise ValueError('INVALID_CAMERA_INPUT')
            frames[name]=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        i=self.sequence;self.sequence+=1
        source=self.directory/f'input_{i:06d}.npz';dest=self.directory/f'output_{i:06d}.npy'
        np.savez(source,state=state,**frames)
        self.proc.stdin.write(json.dumps({'input':str(source),'output':str(dest),'seed':2026122000+i})+'\n');self.proc.stdin.flush()
        response=self._receive(3.)
        if response.get('status')!='OK':raise RuntimeError('JAX_INFERENCE_FAILURE '+str(response))
        value=np.load(dest,allow_pickle=False)
        if value.shape!=(50,6) or not np.isfinite(value).all():raise ValueError('INVALID_ACTION_CHUNK')
        source.unlink();dest.unlink()
        self.last_metrics={'model_inference_host_wall_s':response['seconds'],'model_total_s':time.monotonic()-started}
        return value

    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:self.proc.wait(timeout=5.)
                except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait(timeout=2.)
            for stream in (self.proc.stdin,self.proc.stdout):
                if stream:stream.close()
        if hasattr(self,'stderr'):self.stderr.close()
