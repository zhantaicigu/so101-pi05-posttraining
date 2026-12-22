"""Atomic, checksummed, streamed checkpoints. Loading never stages the whole state on CPU."""
from pathlib import Path
import gc,hashlib,json,os,shutil
import numpy as np

def atomic_json(path,value):
 path=Path(path);tmp=path.with_name(path.name+'.tmp')
 with tmp.open('w') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)

def digest_array(arr):return hashlib.sha256(memoryview(np.ascontiguousarray(arr)).cast('B')).hexdigest()

def save_tree(path,tree,metadata):
 import jax
 path=Path(path);tmp=path.with_name(path.name+'.incomplete')
 if path.exists() or tmp.exists():raise FileExistsError(f'Checkpoint already exists: {path} or {tmp}')
 tmp.mkdir(parents=True)
 # Copy bounded slices, never device_get a whole model/optimizer tree or large leaf.
 # JAX caches full-leaf host transfers; streaming slices avoids that RAM spike.
 def slice_array(array,start,length):return jax.lax.dynamic_slice_in_dim(array,start,length)
 reader=jax.jit(slice_array,static_argnums=(2,))
 records=[]
 for i,(key,arr) in enumerate(jax.tree_util.tree_flatten_with_path(tree)[0]):
  name=f'{i:04d}.npy';shape=tuple(arr.shape);dtype=np.dtype(arr.dtype)
  mapped=np.lib.format.open_memmap(tmp/name,mode='w+',dtype=dtype,shape=shape)
  host_flat=mapped.reshape(-1);device_flat=arr.reshape(-1)
  block=max(1,(16*1024*1024)//dtype.itemsize);digest=hashlib.sha256()
  for offset in range(0,int(arr.size),block):
   length=min(block,int(arr.size)-offset)
   piece=reader(device_flat,np.int32(offset),length)
   host=np.asarray(jax.device_get(piece))
   host_flat[offset:offset+length]=host
   digest.update(memoryview(np.ascontiguousarray(host)).cast('B'))
   del host,piece
  mapped.flush();del host_flat;mapped._mmap.close();del mapped,device_flat
  with (tmp/name).open('rb') as f:os.fsync(f.fileno())
  records.append({'path':jax.tree_util.keystr(key),'file':name,'shape':list(shape),'dtype':str(dtype),'sha256':digest.hexdigest(),'bytes':int(arr.size)*dtype.itemsize})
 atomic_json(tmp/'manifest.json',{'format':'streamed-npy-pytree-v1','metadata':metadata,'arrays':records})
 os.rename(tmp,path)
 gc.collect()
 return sum(r['bytes'] for r in records)

def restore_tree(path,shape_tree):
 import jax
 path=Path(path);manifest=json.loads((path/'manifest.json').read_text())
 shapes,treedef=jax.tree_util.tree_flatten_with_path(shape_tree)
 records=manifest['arrays']
 if len(shapes)!=len(records):raise ValueError('Checkpoint tree does not match current optimizer/model')
 leaves=[]
 for (key,spec),r in zip(shapes,records):
  if jax.tree_util.keystr(key)!=r['path']:raise ValueError('Checkpoint array path mismatch')
  arr=np.load(path/r['file'],mmap_mode='r',allow_pickle=False)
  try:
   if list(arr.shape)!=r['shape'] or tuple(arr.shape)!=tuple(spec.shape) or str(arr.dtype)!=str(spec.dtype):raise ValueError('Shape or dtype mismatch')
   if digest_array(arr)!=r['sha256']:raise ValueError('Checkpoint checksum mismatch: '+r['file'])
   source=np.array(arr,copy=True) if jax.devices()[0].platform=='cpu' else arr
   gpu=jax.device_put(source,jax.devices()[0],may_alias=False);jax.block_until_ready(gpu);leaves.append(gpu)
  finally:arr._mmap.close()
 return treedef.unflatten(leaves),manifest['metadata']

def prune_checkpoints(root,keep=2):
 root=Path(root)
 complete=sorted(p for p in root.glob('step_*') if p.is_dir() and p.name[5:].isdigit() and (p/'manifest.json').exists())
 for old in complete[:-keep]:shutil.rmtree(old)
