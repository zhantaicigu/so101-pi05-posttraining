#!/usr/bin/env python3
"""SO101 model 03 full-parameter PI05 training; all step counts refer to optimizer updates."""
import argparse,collections,dataclasses,fcntl,gc,hashlib,json,math,os,shutil,signal,sys,time,traceback
from pathlib import Path
import numpy as np
from checkpoint_io import atomic_json,save_tree,restore_tree,prune_checkpoints
HERE=Path(__file__).resolve().parent
SOURCE=Path(os.environ['OPENPI_ROOT']).resolve()
AUDIT=Path(os.environ['SO101_TRAINING_DATA']).resolve()
BASE=Path(os.environ['PI05_BASE_PARAMS']).resolve()
DATAFILES=['train_manifest.csv','validation_manifest.csv','test_manifest.csv','norm_stats.json','technical_results.json','model_contract.json']
PROFILES={'pilot-fp32':('float32',1,100),'pilot-accum4':('bfloat16',4,100),'bf16-accum4':('bfloat16',4,5000),'bf16-baseline':('bfloat16',1,5000),'fp32-train':('float32',1,5000)}

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()

def verify_data(snapshot):
 import csv
 audit=json.loads((snapshot/'technical_results.json').read_text())
 for r in audit['results']:
  root=Path(r['root'])
  for rel,digest in r['files'].items():
   if sha(root/rel)!=digest:raise RuntimeError('Dataset changed since review: '+str(root/rel))
 sets={s:list(csv.DictReader((snapshot/f'{s}_manifest.csv').open())) for s in ['train','validation','test']}
 ids={s:{r['dataset_instance_id'] for r in rows} for s,rows in sets.items()}
 if [len(ids[s]) for s in sets]!=[79,5,5]:raise ValueError('Expected model 03 dataset split 79/5/5')
 if ids['train']&ids['validation'] or ids['train']&ids['test'] or ids['validation']&ids['test']:raise ValueError('Split leakage')
 groups={s:{r['scene_group_id'] for r in rows} for s,rows in sets.items()}
 if groups['train']&groups['validation'] or groups['train']&groups['test'] or groups['validation']&groups['test']:raise ValueError('Scene-group leakage')
 return {'files':{f:sha(snapshot/f) for f in DATAFILES},'counts':{s:len(rows) for s,rows in sets.items()}}

def parser():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--profile',choices=PROFILES,default='bf16-accum4');p.add_argument('--run-dir',type=Path,required=True)
 p.add_argument('--stop-after',type=int,help='Cumulative optimizer updates; never restarts learning-rate schedule')
 p.add_argument('--resume',action='store_true');p.add_argument('--check-only',action='store_true')
 p.add_argument('--checkpoint-steps',type=int,nargs='+',help='Only these optimizer steps receive scheduled full checkpoints')
 p.add_argument('--no-best-save',action='store_true',help='Log validation scores without writing extra best weights')
 p.add_argument('--save-every',type=int);p.add_argument('--validate-every',type=int);p.add_argument('--validation-anchors',type=int);p.add_argument('--validation-repeats',type=int)
 return p

def install_augmentation(jax,jnp,api):
 import augmax
 original=api.preprocess_observation
 def preprocess(rng,observation,*,train=False,**kwargs):
  ob=original(rng,observation,train=False,**kwargs)
  if not train:return ob
  images={}
  for idx,(name,image) in enumerate(ob.images.items()):
   transforms=[]
   if 'wrist' not in name:
    h,w=image.shape[1:3];transforms=[augmax.RandomCrop(int(w*.95),int(h*.95)),augmax.Resize(w,h),augmax.Rotate((-5,5))]
   transforms.append(augmax.ColorJitter(brightness=.1,contrast=.1,saturation=.05))
   keys=jax.random.split(jax.random.fold_in(rng,idx),image.shape[0])
   images[name]=jax.vmap(augmax.Chain(*transforms))(keys,image/2+.5)*2-1
  return dataclasses.replace(ob,images=images)
 api.preprocess_observation=preprocess

class Sampler:
 def __init__(self,dataset,seed):
  self.dataset=dataset;self.rng=np.random.default_rng(seed)
  self.groups={g:[r for r in dataset.rows if r['task_id']==g] for g in ['recaptured_A','recaptured_B']}
 def next(self):
  group=list(self.groups)[int(self.rng.integers(len(self.groups)))];rows=self.groups[group]
  row=rows[self.rng.integers(len(rows))];anchor=int(self.rng.integers(int(row['frames'])))
  return self.dataset.get_batch(row['dataset_instance_id'],anchor)

def main():
 args=parser().parse_args();out=args.run_dir.resolve();out.mkdir(parents=True,exist_ok=True)
 lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if args.resume:
  config=json.loads((out/'config.json').read_text())
  if config.get('schema')!=1:raise ValueError('Unsupported run config')
  for k in ['save_every','validate_every','validation_anchors','validation_repeats']:
   if getattr(args,k) is not None:raise ValueError('Resume keeps saved config; only --stop-after may change')
 else:
  dtype,accum,default_stop=PROFILES[args.profile]
  pilot=args.profile.startswith('pilot')
  config={'schema':1,'profile':args.profile,'dtype':dtype,'accum':accum,'batch_size':1,'seed':42,'total_schedule_steps':20000,'warmup_steps':500,'peak_lr':1e-5,'end_lr':1e-6,'ema':None,'base':str(BASE),'augmentation':'mild_v1','save_every':args.save_every if args.save_every is not None else (50 if pilot else 1000),'validate_every':args.validate_every if args.validate_every is not None else (50 if pilot else 250),'validation_anchors':args.validation_anchors if args.validation_anchors is not None else 5,'validation_repeats':args.validation_repeats if args.validation_repeats is not None else 3,'default_stop':default_stop,'checkpoint_steps':sorted(set(args.checkpoint_steps)) if args.checkpoint_steps else None,'save_best':not args.no_best_save}
 stop=args.stop_after if args.stop_after is not None else config['default_stop']
 if not 1<=stop<=20000:raise ValueError('--stop-after must be 1..20000')
 if config.get('checkpoint_steps') and any(not 1<=s<=20000 for s in config['checkpoint_steps']):raise ValueError('Checkpoint steps must be in 1..20000')
 if config.get('checkpoint_steps'):config['save_every']=0
 if args.resume and (args.checkpoint_steps is not None or args.no_best_save):raise ValueError('Resume uses saved checkpoint policy')
 if config['validation_anchors']<1 or config['validation_repeats']<1 or config['save_every']<0 or config['validate_every']<0:raise ValueError('Invalid intervals or validation size')
 snapshot=out/'data' if args.resume else AUDIT
 fingerprint=verify_data(snapshot)
 if not BASE.is_dir():raise FileNotFoundError('Official base checkpoint missing: '+str(BASE))
 code_hashes={f:sha(HERE/f) for f in ['train.py','dataset.py','checkpoint_io.py','masked_loss.py']}
 if args.resume:
  if fingerprint!=config['data_fingerprint'] or code_hashes!=config['code_fingerprint']:raise RuntimeError('Code/data fingerprint differs from saved run')
 elif not args.check_only:
  if (out/'config.json').exists():raise FileExistsError('Run already exists; use --resume or a new --run-dir')
  (out/'data').mkdir(exist_ok=False)
  for f in DATAFILES:shutil.copy2(AUDIT/f,out/'data'/f)
  (out/'source').mkdir(exist_ok=False)
  for f in code_hashes:shutil.copy2(HERE/f,out/'source'/f)
  config.update(data_fingerprint=fingerprint,code_fingerprint=code_hashes)
  atomic_json(out/'config.json',config)
 if args.check_only:
  print(json.dumps({'status':'CHECK_PASS','profile':config['profile'],'stop_after':stop,'fingerprint':fingerprint},indent=2));return
 # Two scheduled full FP32 states are about 38 GiB each (measured model 02).
 # Reserve 40 GiB per planned state plus 50 GiB for temporary files and runtime.
 required=((40*len(config['checkpoint_steps'])+50) if config.get('checkpoint_steps') and not config.get('save_best',True) else (100 if config['profile'].startswith('pilot') or stop<=10 else 250))*2**30
 if shutil.disk_usage(out).free<required:raise RuntimeError(f'Need {required/2**30:.0f} GiB free for checkpoint rotation')
 sys.path.insert(0,str(SOURCE));import jax,jax.numpy as jnp,flax.nnx as nnx,optax
 from openpi.models import model as api,pi0_config
 from openpi.training import optimizer as optim,utils
 from masked_loss import masked_flow_loss
 from dataset import PosttrainDataset
 jax.config.update('jax_default_matmul_precision','highest')
 if jax.default_backend()!='gpu':raise RuntimeError('A CUDA GPU is required')
 jax.config.update('jax_compilation_cache_dir',str(out/'jax_cache'))
 install_augmentation(jax,jnp,api)
 status={'status':'RUNNING','step':0,'micro_steps':0,'config':config,'started_at':time.time()}
 def event(stage,**kw):
  row={'time':time.time(),'stage':stage,**kw};print(json.dumps(row),flush=True)
  with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  atomic_json(out/'status.json',status)
 try:
  event('gpu_ready',devices=[d.device_kind for d in jax.devices()],dtype=config['dtype'],accum=config['accum'])
  cfg=pi0_config.Pi0Config(pi05=True,dtype=config['dtype'])
  schedule=optim.CosineDecaySchedule(warmup_steps=config['warmup_steps'],decay_steps=config['total_schedule_steps'],peak_lr=config['peak_lr'],decay_lr=config['end_lr'])
  inner=optim.create_optimizer(optim.AdamW(),schedule)
  tx=optax.MultiSteps(inner,every_k_schedule=config['accum'],use_grad_mean=True) if config['accum']>1 else inner
  train=PosttrainDataset('train',out/'data');val=PosttrainDataset('validation',out/'data');sampler=Sampler(train,config['seed'])
  micro=0;best=None
  if args.resume:
   cp=Path(json.loads((out/'latest.json').read_text())['path']);event('restore_start',path=str(cp))
   model=nnx.eval_shape(cfg.create,jax.random.key(0));graph,state=nnx.split(model);del model
   opt_shape=jax.eval_shape(tx.init,state.filter(nnx.Param))
   shape={'params':state.to_pure_dict(),'opt_state':opt_shape,'step':jax.ShapeDtypeStruct((),jnp.int32)}
   loaded,meta=restore_tree(cp,shape)
   if meta['config']!=config:raise ValueError('Checkpoint config mismatch')
   state.replace_by_pure_dict(loaded['params'])
   ts=utils.TrainState(step=loaded['step'],params=state,model_def=graph,opt_state=loaded['opt_state'],tx=tx,ema_decay=None,ema_params=None)
   micro=meta['micro_steps'];sampler.rng.bit_generator.state=meta['sampler_state'];best=meta.get('best')
   if (out/'best.json').exists():best=json.loads((out/'best.json').read_text())['score']
   del loaded,shape,state,opt_shape
  else:
   event('base_restore_start');params=api.restore_params(config['base']);model=cfg.load(params,remove_extra_params=False);graph,state=nnx.split(model);del params,model
   count=sum(x.size for x in jax.tree.leaves(state.filter(nnx.Param)))
   if count!=3353433872 or any(x.dtype!=jnp.float32 for x in jax.tree.leaves(state)):raise ValueError('Expected all 3.353B FP32 trainable parameters')
   ts=utils.TrainState(step=jnp.array(0,jnp.int32),params=state,model_def=graph,opt_state=tx.init(state.filter(nnx.Param)),tx=tx,ema_decay=None,ema_params=None);del state
  gc.collect();jax.block_until_ready(ts)
  status.update(step=int(ts.step),micro_steps=micro);event('state_ready')
  if int(ts.step)>=stop:raise ValueError('Stop target must exceed restored checkpoint step')
  def update(st,key,ob,ac,mask):
   model=nnx.merge(st.model_def,st.params);model.train()
   def loss_fn(m):return masked_flow_loss(m,key,ob,ac,mask,train=True)
   loss,grads=nnx.value_and_grad(loss_fn,argnums=nnx.DiffState(0,nnx.Param))(model)
   raw_norm=optax.global_norm(grads)
   updates,newopt=st.tx.update(grads,st.opt_state,st.params)
   params=optax.apply_updates(st.params,updates)
   increment=(newopt.gradient_step>st.opt_state.gradient_step).astype(jnp.int32) if config['accum']>1 else jnp.array(1,jnp.int32)
   return dataclasses.replace(st,step=st.step+increment,params=params,opt_state=newopt),{'loss':loss,'micro_grad_norm':raw_norm}
  do_update=jax.jit(update,donate_argnums=(0,))
  def eval_loss(params,key,ob,ac,mask):
   model=nnx.merge(graph,params);model.eval();return masked_flow_loss(model,key,ob,ac,mask,train=False)
  do_eval=jax.jit(eval_loss)
  val_batches=[]
  if config['validate_every']:
   for row in val.rows:
    n=int(row['frames']);anchors=np.linspace(0,max(0,n-50),config['validation_anchors'],dtype=int)
    for anchor in anchors:val_batches.append((row['task_id'],val.get_batch(row['dataset_instance_id'],int(anchor))))
  def validate():
   groups=collections.defaultdict(list);t=time.monotonic()
   for idx,(group,batch) in enumerate(val_batches):
    for rep in range(config['validation_repeats']):
     key=jax.random.fold_in(jax.random.key(20261219),idx*config['validation_repeats']+rep)
     value=float(do_eval(ts.params,key,batch['observation'],batch['actions'],batch['action_loss_mask']))
     if not math.isfinite(value):raise FloatingPointError('Nonfinite validation loss')
     groups[group].append(value)
   losses={g:float(np.mean(v)) for g,v in groups.items()};score=float(np.mean(list(losses.values())))
   row={'step':int(ts.step),'score':score,'by_task':losses,'seconds':time.monotonic()-t}
   with (out/'validation.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   event('validation',**row);return score
  def metadata():return {'config':config,'micro_steps':micro,'sampler_state':sampler.rng.bit_generator.state,'best':best}
  def save_full():
   cp=out/'checkpoints'/f'step_{int(ts.step):09d}'
   if cp.exists():return
   event('checkpoint_start',step=int(ts.step));t=time.monotonic()
   size=save_tree(cp,{'params':ts.params.to_pure_dict(),'opt_state':ts.opt_state,'step':ts.step},metadata())
   atomic_json(out/'latest.json',{'step':int(ts.step),'path':str(cp)})
   prune_checkpoints(out/'checkpoints',len(config['checkpoint_steps']) if config.get('checkpoint_steps') else 2)
   if config.get('checkpoint_steps') and int(ts.step) in config['checkpoint_steps'] and (out/'policy_transition_state').exists():shutil.rmtree(out/'policy_transition_state')
   event('checkpoint_complete',step=int(ts.step),bytes=size,seconds=time.monotonic()-t)
  interrupted=False
  def stop_signal(signum,frame):
   nonlocal interrupted
   interrupted=True
  signal.signal(signal.SIGINT,stop_signal);signal.signal(signal.SIGTERM,stop_signal)
  times=[];tick=time.monotonic();losses=[];task_losses=collections.defaultdict(list);last_val=None
  while int(ts.step)<stop:
   batch=sampler.next();key=jax.random.fold_in(jax.random.key(config['seed']),micro)
   ts,info=do_update(ts,key,batch['observation'],batch['actions'],batch['action_loss_mask']);jax.block_until_ready((ts,info));micro+=1
   lv=float(info['loss']);gn=float(info['micro_grad_norm'])
   if not math.isfinite(lv) or not math.isfinite(gn):raise FloatingPointError('Nonfinite loss or gradient')
   losses.append(lv);task_losses[train.byid[batch['metadata']['id']]['task_id']].append(lv)
   if micro%config['accum']:continue
   step=int(ts.step);elapsed=time.monotonic()-tick;times.append(elapsed);tick=time.monotonic()
   status.update(step=step,micro_steps=micro,gpu_memory=jax.devices()[0].memory_stats())
   metric={'step':step,'micro_steps':micro,'loss':float(np.mean(losses)),'micro_grad_norm_last':gn,'lr':float(schedule.create()(step-1)),'data_and_update_seconds':elapsed,'sample_id':batch['metadata']['id'],'task_loss':{k:float(np.mean(v)) for k,v in task_losses.items()}}
   with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(metric)+'\n')
   losses=[];task_losses.clear()
   if step%20==0 or step<=2 or step==stop:event('train',**metric)
   if config['validate_every'] and (step%config['validate_every']==0 or step==stop):
    score=validate();last_val=step
    if best is None or score<best:
     best=score
     if config.get('save_best',True):
      bp=out/'best_weights'/f'step_{step:09d}'
      save_tree(bp,{'params':ts.params.to_pure_dict()},metadata());atomic_json(out/'best.json',{'step':step,'score':score,'path':str(bp)})
      for old in bp.parent.glob('step_*'):
       if old!=bp and old.is_dir() and old.name[5:].isdigit():shutil.rmtree(old)
     else:atomic_json(out/'best_score.json',{'step':step,'score':score,'weights_saved':False})
   if not config.get('checkpoint_steps') and step in [5000,10000,20000]:save_tree(out/'milestones'/f'step_{step:09d}',{'params':ts.params.to_pure_dict()},metadata())
   scheduled=(step in config['checkpoint_steps']) if config.get('checkpoint_steps') else ((config['save_every'] and step%config['save_every']==0) or step==stop)
   if scheduled:save_full()
   # Exclude evaluation/checkpoint I/O from the next update timer.
   tick=time.monotonic()
   if interrupted:break
  warm=times[2:] or times
  status.update(status='STOPPED' if interrupted else 'COMPLETE',completed_at=time.time(),mean_update_seconds=float(np.mean(warm)),estimate_20k_pure_update_hours=float(np.mean(warm))*20000/3600)
  event('finished',step=int(ts.step),mean_update_seconds=status['mean_update_seconds'],estimate_20k_pure_update_hours=status['estimate_20k_pure_update_hours'])
 except BaseException as exc:
  status.update(status='FAILED',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc());event('failed',error_type=type(exc).__name__,error=str(exc));raise

if __name__=='__main__':main()
