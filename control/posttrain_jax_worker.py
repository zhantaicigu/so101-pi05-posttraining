"""Configurable FP32 OpenPI inference process. Never imports a serial or motor API."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np


def emit(value):
    print(json.dumps(value),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--serve',action='store_true')
    args=parser.parse_args()
    c=json.loads(args.config.read_text())
    os.environ.update(SO101_RUN_DIR=c['model_bundle'],OPENPI_ROOT=c['openpi_source'],PALIGEMMA_TOKENIZER=c['tokenizer'])
    directory=Path(c['jax_ipc_directory']).resolve()
    task=c['task_instruction']
    if not isinstance(task,str) or not task.strip():raise ValueError('EMPTY_TASK')
    with contextlib.redirect_stdout(sys.stderr):
        from posttrain_openpi_runtime import Runtime,RUN,jax
        checkpoint=Path(c['checkpoint']).resolve()
        step=int(checkpoint.name.removeprefix('step_'))
        if checkpoint!=RUN/'checkpoints'/f'step_{step:09d}':raise ValueError('UNSUPPORTED_TRAINING_RUN')
        if c['compile_model'] is not True:raise ValueError('JAX_COMPILE_REQUIRED')
        if jax.default_backend()!='gpu':raise ValueError('GPU_BACKEND_REQUIRED')
        model=Runtime(denoise_steps=c['flow_matching_steps'])
        loaded=model.load(step)
    report={'checkpoint':loaded,'task':task,'fm_steps':c['flow_matching_steps'],'dtype':'float32','matmul_precision':'highest','normalization':c['normalization'],'state_conditioning':c['state_conditioning'],'padding':'6 active action dimensions; padded 26 dimensions remain zero at every denoise step','runtime_sha256':hashlib.sha256((Path(__file__).parent/'posttrain_openpi_runtime.py').read_bytes()).hexdigest(),'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (directory/'model_load.json').write_text(json.dumps(report,indent=2))
    emit({'status':'READY','report':report})
    if not args.serve:return
    for line in sys.stdin:
        try:
            request=json.loads(line)
            if request.get('command')=='quit':return
            source=Path(request['input']).resolve();output=Path(request['output']).resolve()
            if source.parent!=directory or output.parent!=directory:raise ValueError('IPC_PATH_OUTSIDE_RUN')
            with np.load(source,allow_pickle=False) as item:
                state=np.asarray(item['state'],np.float32)
                if state.shape!=(6,) or not np.isfinite(state).all():raise ValueError('INVALID_STATE')
                for name in ('top','wrist'):
                    if item[name].shape!=(480,640,3) or item[name].dtype!=np.uint8:raise ValueError('INVALID_IMAGE '+name)
                with contextlib.redirect_stdout(sys.stderr):
                    started=time.monotonic()
                    obs=model.observation(state,item['top'],item['wrist'],task)
                    actions=model.predict(obs,jax.random.key(int(request['seed'])))
                    elapsed=time.monotonic()-started
            if actions.shape!=(50,6) or not np.isfinite(actions).all():raise ValueError('INVALID_ACTIONS')
            np.save(output,actions,allow_pickle=False)
            emit({'status':'OK','seconds':elapsed,'output':str(output)})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr);emit({'status':'ERROR','error':str(exc)});return


if __name__=='__main__':main()
