"""Local fixed-shape PI05 runtime. No camera/servo connection or weight writes."""
import os
import time
from pathlib import Path
import numpy as np

class PolicyRuntime:
    def __init__(self, config):
        os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','1')
        os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR','/tmp/so101_author_compile_cache')
        import torch
        self.torch=torch;self.c=config;self.device=torch.device(config.get('device','cuda'))
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLASH_PALIGEMMA_PATH=config['tokenizer'])
        from vlash.policies.pi05.modeling_pi05 import PI05Policy
        from vlash.policies.pi05.modeling_pi05 import PreTrainedConfig
        cfg=PreTrainedConfig.from_pretrained(config['checkpoint'],local_files_only=True)
        # Load eager once; torch.compile is installed exactly once after weights load.
        cfg.compile_model=False;cfg.device=str(self.device);cfg.num_inference_steps=config['flow_matching_steps'];cfg.n_action_steps=50;cfg.empty_cameras=1
        self.policy=PI05Policy.from_pretrained(config['checkpoint'],config=cfg,local_files_only=True)
        if not self.policy.config.state_cond:raise ValueError('FIXED_SHAPE_RUNTIME_REQUIRES_STATE_COND')
        self.eager_sample=self.policy.model.sample_actions;self.sample_callable=self.eager_sample
        self.compile_installations=0;self.compiled=False;self.signature=None;self.last_raw=None;self.last_metrics={}
        def capture_sample(*a,**kw):
            value=self.sample_callable(*a,**kw);self.last_raw=value.detach();return value
        self.policy.model.sample_actions=capture_sample

    def enable_compile(self):
        if self.compiled:return
        # Preserve eager bf16 rounding boundaries instead of fusing away precision casts.
        self.sample_callable=self.torch.compile(self.eager_sample,options={'emulate_precision_casts':True,'force_same_precision':True},dynamic=False,fullgraph=False)
        self.compiled=True;self.compile_installations+=1
        self.policy.config.compile_model=True

    def batch(self, observation):
        import cv2
        from vlash.utils import prepare_observation_for_inference
        state=np.asarray(observation['policy_state'],dtype=np.float32)
        if state.shape!=(6,) or not np.isfinite(state).all():raise ValueError('INVALID_POLICY_STATE')
        b={'observation.state':state.copy()}
        for name,slot in [('top','base_0_rgb'),('wrist','left_wrist_0_rgb')]:
            frame=observation['frames'][name][0]
            if frame.shape!=(480,640,3) or frame.dtype!=np.uint8:raise ValueError('INVALID_CAMERA_INPUT')
            b['observation.images.'+slot]=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        b=prepare_observation_for_inference(b,self.device,self.c['task_instruction'],'so101_follower')
        # state_cond=True keeps prompt length fixed for a fixed task without changing token padding semantics.
        sig=(tuple(state.shape),self.c['task_instruction'],tuple((k,tuple(v.shape),str(v.dtype)) for k,v in b.items() if hasattr(v,'shape')))
        if self.signature is not None and sig!=self.signature:raise RuntimeError('INFERENCE_SHAPE_OR_TASK_CHANGED')
        self.signature=sig
        return b

    def predict(self,observation,noise=None):
        torch=self.torch;t=time.monotonic();b=self.batch(observation);prepared=time.monotonic()
        if noise is None:
            noise=self.policy.model.sample_noise((1,50,self.policy.config.max_action_dim),self.device)
        with torch.inference_mode():z=self.policy.predict_action_chunk(b,noise=noise)
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        finished=time.monotonic();out=z.detach().float().cpu().numpy()[0]
        if out.shape!=(50,6) or not np.isfinite(out).all():raise RuntimeError('INVALID_MODEL_CHUNK')
        self.last_metrics={'model_prepare_s':prepared-t,'model_inference_host_wall_s':finished-prepared,'model_total_s':time.monotonic()-t}
        return out

    def warmup(self,observation):
        if self.c.get('compile_model',True):self.enable_compile()
        times=[]
        for _ in range(self.c.get('compile_warmup_iterations',3)):
            t=time.monotonic();self.predict(observation);times.append(time.monotonic()-t)
        return {'iterations':len(times),'wall_seconds':times,'compile_installations':self.compile_installations,'compiled':self.compiled}
