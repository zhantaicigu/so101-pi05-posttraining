"""Read-only JAX PI05 checkpoint runtime matching the reviewed self-collected data contract."""
from pathlib import Path
import sys,json,hashlib,time,gc,os
import numpy as np
RUN=Path(os.environ['SO101_RUN_DIR']).resolve()
SOURCE=Path(os.environ['OPENPI_ROOT']).resolve()
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'training/model_2'),str(SOURCE)]
import jax,jax.numpy as jnp,flax.nnx as nnx
from openpi.models import model as api,pi0_config
from openpi.models.pi0 import make_attn_mask
from openpi.shared import normalize,image_tools
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi import transforms
from masked_loss import masked_flow_loss
from dataset import PosttrainDataset,TOKENIZER
import sentencepiece

class Runtime:
 def __init__(self,denoise_steps=15):
  jax.config.update('jax_default_matmul_precision','highest')
  self.config=pi0_config.Pi0Config(pi05=True,dtype='float32');self.denoise_steps=denoise_steps
  abstract=nnx.eval_shape(self.config.create,jax.random.key(0));self.graph,self.shape=nnx.split(abstract)
  stats=normalize.deserialize_json((RUN/'data/norm_stats.json').read_text())
  self.normalizer=transforms.Normalize(stats,use_quantiles=True)
  self.unnormalizer=lambda data:{k:transforms.Unnormalize({k:stats[k]},use_quantiles=True)({k:v})[k] for k,v in data.items()}
  self.tokenizer=PaligemmaTokenizer.__new__(PaligemmaTokenizer);self.tokenizer._max_len=200;self.tokenizer._tokenizer=sentencepiece.SentencePieceProcessor(model_file=str(TOKENIZER))
  graph=self.graph;denoise=self.denoise_steps
  def score(params,key,obs,actions,mask):
   m=nnx.merge(graph,params);m.eval();return masked_flow_loss(m,key,obs,actions,mask,train=False)
  def sample(params,key,obs):
   m=nnx.merge(graph,params);m.eval();obs=api.preprocess_observation(None,obs,train=False)
   noise=jnp.pad(jax.random.normal(key,(1,50,6)),((0,0),(0,0),(0,26)))
   prefix,pm,par=m.embed_prefix(obs)
   _,cache=m.PaliGemma.llm([prefix,None],mask=make_attn_mask(pm,par),positions=jnp.cumsum(pm,axis=1)-1)
   dt=-1./denoise
   def one_step(i,x):
    t=jnp.broadcast_to(1.+i*dt,(1,))
    suffix,sm,sar,cond=m.embed_suffix(obs,x,t)
    mask=jnp.concatenate([jnp.repeat(pm[:,None,:],suffix.shape[1],axis=1),make_attn_mask(sm,sar)],axis=-1)
    pos=jnp.sum(pm,axis=-1)[:,None]+jnp.cumsum(sm,axis=1)-1
    (_,out),_=m.PaliGemma.llm([None,suffix],mask=mask,positions=pos,kv_cache=cache,adarms_cond=[None,cond])
    velocity=m.action_out_proj(out[:,-50:])
    # Training explicitly zeros the padded 26D action/noise, so maintain that invariant during every denoising step.
    return jnp.pad((x+dt*velocity)[...,:6],((0,0),(0,0),(0,26)))
   return jax.lax.fori_loop(0,denoise,one_step,noise)
  self.score=jax.jit(score);self.sample=jax.jit(sample);self.params=None;self.label=None
 def load(self,label):
  if self.params is not None:self.params=None;gc.collect()
  if label=='base':
   pure=api.restore_params(os.environ['PI05_BASE_PARAMS'])
   model=self.config.load(pure,remove_extra_params=False);_,self.params=nnx.split(model);del model,pure
   result={'label':'base','parameter_count':sum(x.size for x in jax.tree.leaves(self.params))}
  else:
   cp=RUN/'checkpoints'/f'step_{int(label):09d}';manifest=json.loads((cp/'manifest.json').read_text())
   records=[r for r in manifest['arrays'] if r['path'].startswith("['params']")]
   paths,definition=jax.tree_util.tree_flatten_with_path({'params':self.shape.to_pure_dict()})
   assert len(paths)==len(records)==51
   leaves=[]
   for (key,spec),rec in zip(paths,records):
    assert jax.tree_util.keystr(key)==rec['path']
    arr=np.load(cp/rec['file'],mmap_mode='r',allow_pickle=False)
    try:
     assert tuple(arr.shape)==spec.shape and str(arr.dtype)=='float32'
     assert hashlib.sha256(memoryview(np.ascontiguousarray(arr)).cast('B')).hexdigest()==rec['sha256']
     device=jax.device_put(arr,jax.devices()[0],may_alias=False);jax.block_until_ready(device);leaves.append(device)
    finally:arr._mmap.close()
   pure=definition.unflatten(leaves)['params'];state=jax.tree.map(lambda v:v,self.shape);state.replace_by_pure_dict(pure);self.params=state
   result={'label':label,'parameter_count':sum(x.size for x in jax.tree.leaves(state)),'parameter_array_hashes_verified':51,'checkpoint':str(cp)}
  assert result['parameter_count']==3353433872
  self.label=label;return result
 def observation(self,state,top,wrist,prompt):
  state=np.asarray(state,np.float32);assert state.shape==(6,)
  normalized=self.normalizer({'state':state})['state'];tokens,mask=self.tokenizer.tokenize(prompt,normalized)
  imgs={name:np.asarray(image_tools.resize_with_pad(image,224,224))[None] for name,image in [('base_0_rgb',top),('left_wrist_0_rgb',wrist)]}
  imgs['right_wrist_0_rgb']=np.zeros((1,224,224,3),np.uint8)
  return api.Observation.from_dict({'image':imgs,'image_mask':{k:np.array([k!='right_wrist_0_rgb']) for k in imgs},'state':np.pad(normalized,(0,26))[None].astype(np.float32),'tokenized_prompt':tokens[None].astype(np.int32),'tokenized_prompt_mask':mask[None]})
 def predict(self,obs,key):
  output=np.asarray(self.sample(self.params,key,obs))[0]
  assert np.isfinite(output).all() and np.all(output[:,6:]==0)
  return self.unnormalizer({'actions':output[:,:6]})['actions']
