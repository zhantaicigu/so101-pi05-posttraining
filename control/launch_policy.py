"""Resolve and log one effective policy configuration before any hardware startup."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import shlex
import time
import uuid
from policy_interface import ROOT as R, resolve_task, provenance, display, effective_parameters
from policy_contract import validate_contract, live_blockers
from run_policy import remove_total_limits
from joint_range import normalize_policy_metadata
from gripper_limits import gripper_minimum


def parser():
    p = argparse.ArgumentParser(
        description='SO101 VLA: preflight reads cameras/feedback and predicts without Goal writes; live permits supervised motor control after START_SUPERVISED.',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=['preflight', 'live'], default=None, help='run mode (default preflight); live requires explicit --task-instruction and confirmation')
    p.add_argument('--config', type=Path, default=None, help='optional experiment JSON overlay on project defaults; default: control/live_policy_config.json; CLI has highest priority')
    p.add_argument('--log-dir', type=Path, help='parent directory for a unique run directory (default: config.log_dir or artifacts/p6)')
    p.add_argument('--task-instruction', type=str, metavar='STRING', help='exact task string; config default: Pick up the green cube block and put it inside the white cup.')
    for flag, typ, text in [
        ('inferences', int, 'deprecated experiment budget; accepted for compatibility, ignored: LIVE runs until Ctrl+C or a fault'),
        ('steps', int, 'points consumed per 50-point chunk, 1..50; config.n_action_steps, default 20'),
        ('overlap', int, 'early-inference trigger lead in steps, 0..steps-1; config.overlap_steps, default 8'),
        ('hz', float, 'control playback frequency in Hz; config.control_hz, shipped default 30'),
        ('joint-max-relative-target', float, 'per-command displacement from real feedback for each of first five joints, degrees; config per-axis caps, default 5'),
        ('gripper-max-relative-target', float, 'per-command displacement from feedback, percentage points in 0..100 gripper domain; config cap, default 8'),
        ('gripper-min-percent', float, 'motor 6 minimum opening target in calibrated percent, 0..100; below-floor targets are clamped; posttrain default 10.5'),
        ('gripper-min-position-ticks', int, 'motor 6 closing floor in encoder ticks; alone derives percent from calibration; with percent both must match'),
        ('no-progress-timeout', float, 'legacy inactive NoProgress timeout in seconds; config.no_progress_timeout_s, default 2'),
        ('tracking-timeout', float, 'legacy inactive Tracking timeout in seconds; config.feedback_tracking_timeout_s, default 1'),
    ]:
        p.add_argument('--'+flag, type=typ, metavar='INT' if typ is int else 'FLOAT', help=text)
    p.add_argument('--relative-target-mode', choices=['bounded','author_compatible'], help='bounded: retain configured caps; author_compatible: no relative truncation, LIVE requires confirmed units')
    p.add_argument('--serial-feedback-mode', choices=['sequential','cached_limits','group_sync_read'], help='sequential baseline or verified session-local static limit cache')
    p.add_argument('--arm-range-policy',choices=['calibrated','servo_hardware'],help='calibrated: reject arm positions outside recorded calibration ranges; servo_hardware: valid encoder domain 0..4095 and unchanged servo limits; gripper checks retained')
    p.add_argument('--elbow-boundary-excess-ticks',type=int,choices=range(5),help='ID3 only: software excess allowance 0..4 ticks; default 4, 0 restores strict rejection; no calibration/register change')
    p.add_argument('--goal-write-mode',choices=['group_sync_write'],help='one six-axis broadcast, no per-axis ACK; default group_sync_write')
    fault=p.add_mutually_exclusive_group()
    fault.add_argument('--keep-alive-on-fault',dest='keep_alive_on_fault',action='store_true',default=None,help='on a LIVE fault pause goals, close hardware resources, and wait for Ctrl+C; posttrain default true')
    fault.add_argument('--exit-on-fault',dest='keep_alive_on_fault',action='store_false',help='exit immediately after fault cleanup, preserving the original failure traceback')
    compile_flags=p.add_mutually_exclusive_group()
    compile_flags.add_argument('--compile-model',dest='compile_model',action='store_true',default=None,help='compile sample_actions once (default true)')
    compile_flags.add_argument('--no-compile-model',dest='compile_model',action='store_false',help='explicit eager inference')
    p.add_argument('--compile-warmup-iterations',type=int,help='fixed-shape model warmups before motor port; default 3')
    p.add_argument('--chunk-boundary-timeout',type=float,help='finite wait for next chunk, seconds; default 0.75')
    p.add_argument('--chunk-execution-timeout',type=float,help='maximum source observation age during 20-step playback, seconds; default 2')
    reuse=p.add_mutually_exclusive_group()
    reuse.add_argument('--feedback-reuse',dest='reuse_cycle_feedback',action='store_true',default=None,help='legacy switch retained; new architecture rejects reuse=true and requires new feedback')
    reuse.add_argument('--no-feedback-reuse',dest='reuse_cycle_feedback',action='store_false',help='disable snapshot reuse for baseline comparison')
    p.add_argument('--control-cycles', type=int, help='deprecated experiment budget; ignored: no LIVE cycle limit')
    p.add_argument('--flow-matching-steps', type=int, help='positive runtime integration steps; default config 15; does not change checkpoint file')
    age = p.add_mutually_exclusive_group()
    age.add_argument('--chunk-max-age', type=float, help='maximum observation age on chunk activation, seconds; config.max_chunk_input_age_s, default 0.75')
    age.add_argument('--max-chunk-input-age', dest='chunk_max_age', type=float, help='compatible alias of --chunk-max-age, seconds')
    release=p.add_mutually_exclusive_group()
    release.add_argument('--release-on-exit', dest='release_on_exit', action='store_true', default=None, help='legacy flag retained but rejected: Torque is manually managed; use independent release_so101.sh')
    release.add_argument('--no-release-on-exit', dest='release_on_exit', action='store_false', help='keep motor power state unchanged on exit (required; default false)')
    p.add_argument('--print-command', action='store_true', help='resolve/display/save only; no model, cameras, serial or live confirmation')
    for name in ['joint-speed','joint-acceleration','joint-budget','gripper-speed','gripper-acceleration','gripper-budget']:
        p.add_argument('--'+name, type=float, help=argparse.SUPPRESS)
    return p


def resolve(a, p):
    """Project defaults < optional experiment JSON < explicit CLI.

    Resolve every CLI override before validation; persist canonical field provenance.
    """
    try:
        default_path=(R/'control/live_policy_config.json').resolve()
        sources={'mode':a._mode_source, 'config':a._config_source}
        layers={'project_defaults':str(default_path),'experiment_config':None,'precedence':['project_defaults','experiment_config','CLI']}
        def merge(dst, incoming, source, prefix=''):
            if not isinstance(incoming,dict):raise ValueError('config must be a JSON object')
            for key,value in incoming.items():
                if not prefix and key=='runtime_interface':continue
                path=prefix+key
                if isinstance(value,dict):
                    if not isinstance(dst.get(key),dict):dst[key]={}
                    merge(dst[key],value,source,path+'.')
                else:
                    dst[key]=copy.deepcopy(value);sources[path]=source
        c={}
        merge(c,json.loads(default_path.read_text()),'project default JSON: '+str(default_path))
        if a.config.resolve()!=default_path:
            layers['experiment_config']=str(a.config.resolve())
            merge(c,json.loads(a.config.read_text()),'experiment JSON: '+str(a.config.resolve()))
        def choose(name,key,default):
            value=getattr(a,name)
            if value is not None:
                value=copy.deepcopy(value);origin='CLI'
            elif key in c:
                value=c[key];origin=sources.get(key,'JSON')
            else:
                value=default;origin='program default'
            c[key]=value;sources[key]=origin;sources[name]=origin
            return value
        runtime={'mode':a.mode}
        for name,key,default in [('steps','n_action_steps',20),('overlap','overlap_steps',8),('hz','control_hz',10.),('release_on_exit','release_on_exit',False)]:
            runtime[name]=choose(name,key,default)
        for name,key,default in [('chunk_max_age','max_chunk_input_age_s',.75),('no_progress_timeout','no_progress_timeout_s',2.),('tracking_timeout','feedback_tracking_timeout_s',1.),('relative_target_mode','relative_target_mode','bounded'),('serial_feedback_mode','serial_feedback_mode','sequential'),('flow_matching_steps','flow_matching_steps',15),('reuse_cycle_feedback','reuse_cycle_feedback',False)]:
            choose(name,key,default)
        for name,key,default in [('compile_model','compile_model',True),('compile_warmup_iterations','compile_warmup_iterations',3),('goal_write_mode','goal_write_mode','group_sync_write'),('chunk_boundary_timeout','chunk_boundary_timeout_s',.75),('chunk_execution_timeout','chunk_execution_timeout_s',2.)]:
            choose(name,key,default)
        choose('elbow_boundary_excess_ticks','elbow_boundary_excess_ticks',0)
        choose('arm_range_policy','arm_range_policy','calibrated')
        choose('keep_alive_on_fault','keep_alive_on_fault',False)
        normalize_policy_metadata(c)
        sources['boundary_policy']=sources['boundary_projection_scope']='derived from arm_range_policy and elbow_boundary_excess_ticks; legacy projection is inactive'
        sources.pop('max_boundary_projection_ticks',None)
        ignored=remove_total_limits(c)
        for name in ('inferences','control_cycles'):
            if getattr(a,name) is not None:ignored['CLI.'+name]=getattr(a,name)
            sources.pop(name,None)
        for key in ('inferences','control_cycles','live_cycles'):sources.pop(key,None)
        if ignored:print('Deprecated experiment totals ignored (no LIVE limits):',ignored,flush=True)
        runtime['inferences']=None
        c['task_instruction']=resolve_task(c,a.task_instruction)
        if a.task_instruction is not None:sources['task_instruction']='CLI'
        else:sources.setdefault('task_instruction','program default')
        c['mode']=a.mode;sources['mode']=a._mode_source
        if a.mode=='live' and a.task_instruction is None:
            raise ValueError('live requires explicit --task-instruction; START_SUPERVISED is still required at runtime')
        if any(type(runtime[k]) is not int for k in ['steps','overlap']):raise ValueError('steps/overlap must be integers')
        if not 1<=runtime['steps']<=50 or not 0<=runtime['overlap']<runtime['steps']:
            raise ValueError('require steps1..50, overlap0..steps-1')
        if c['relative_target_mode']=='author_compatible' and (a.joint_max_relative_target is not None or a.gripper_max_relative_target is not None):
            raise ValueError('author_compatible conflicts with explicit relative cap CLI options; caps are inactive, not silently applied')
        caps=c['max_relative_target']
        if not isinstance(caps,dict):raise ValueError('max_relative_target must be an object')
        for name,keys in [('joint_max_relative_target',[n+'.pos' for n in c['axis_order'][:5]]),('gripper_max_relative_target',['gripper.pos'])]:
            value=getattr(a,name)
            for key in keys:
                if value is not None:caps[key]=value;sources['max_relative_target.'+key]='CLI'
            origins={sources.get('max_relative_target.'+key,'JSON') for key in keys}
            sources[name]=next(iter(origins)) if len(origins)==1 else 'mixed: see per-axis sources'
        cap_origins={sources.get('max_relative_target.'+key,'JSON') for key in caps}
        sources['max_relative_target']=next(iter(cap_origins)) if len(cap_origins)==1 else 'mixed: see per-axis sources'
        for name in ('gripper_min_percent','gripper_min_position_ticks'):
            value=getattr(a,name)
            if value is not None:c[name]=value;sources[name]='CLI'
        if a.gripper_min_percent is not None and a.gripper_min_position_ticks is None:
            gripper=json.loads(Path(c['calibration']).read_text())['gripper']
            # Re-derive the integer floor when the percentage changes, instead
            # of retaining a stale tick value inherited from the JSON overlay.
            minimum=gripper_minimum({k:v for k,v in c.items() if k!='gripper_min_position_ticks'},(gripper['range_min'],gripper['range_max']))
            c['gripper_min_position_ticks']=minimum['position_ticks']
            sources['gripper_min_position_ticks']='derived from CLI gripper_min_percent and calibration; ceil toward opening'
        elif a.gripper_min_position_ticks is not None and a.gripper_min_percent is None:
            gripper=json.loads(Path(c['calibration']).read_text())['gripper']
            lo,hi=gripper['range_min'],gripper['range_max']
            ticks=a.gripper_min_position_ticks
            if not lo<=ticks<=hi:raise ValueError('GRIPPER_MIN_TICKS_OUTSIDE_CALIBRATION')
            percent=(ticks-lo)/(hi-lo)*100.0
            # Prevent floating-point roundoff from moving the requested floor
            # one encoder tick toward opening when converted back with ceil.
            if math.ceil(lo+(hi-lo)*percent/100.0)>ticks:
                percent=math.nextafter(percent,-math.inf)
            c['gripper_min_percent']=percent
            sources['gripper_min_percent']='derived from CLI gripper_min_position_ticks and calibration'
        positives={'hz':runtime['hz'], 'chunk_max_age':c['max_chunk_input_age_s'], 'no_progress_timeout':c['no_progress_timeout_s'], 'tracking_timeout':c['feedback_tracking_timeout_s'], **caps}
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in positives.values()):
            raise ValueError('frequency, timeouts and relative target caps must be positive finite numbers')
        if type(runtime['release_on_exit']) is not bool:raise ValueError('release_on_exit must be boolean')
        if any(getattr(a,n.replace('-','_')) is not None for n in ['joint-speed','joint-acceleration','joint-budget','gripper-speed','gripper-acceleration','gripper-budget']):
            raise ValueError('Removed velocity/acceleration/path limiter options; use relative target caps')
        validate_contract(c)
        c['relative_caps_active']=c['relative_target_mode']=='bounded'
        c['active_control_mechanisms']=[('LEROBOT_MAX_RELATIVE_TARGET' if c['relative_caps_active'] else 'AUTHOR_TARGET_IDENTITY'),'COMPLETE_GROUP_FEEDBACK','GROUP_SEND_RESULT','HARDWARE_RANGE','CAMERA_FRESHNESS','MANUAL_STOP','FAULT_LATCH','CHUNK_BOUNDARY_TIMEOUT','CHUNK_EXECUTION_DEADLINE','TIMEOUT_STOP']
        sources['relative_caps_active']=sources['active_control_mechanisms']='derived from relative_target_mode'
        c['max_control_cycle_s']=max(.2,3/runtime['hz'])
        sources['max_control_cycle_s']='derived:max(0.2,3/hz), unchanged launcher rule'
        for key,default in [('checkpoint',R/'Base/checkpoint/so101-pi05-base'),('tokenizer',R/'Base/assets/paligemma-3b-pt-224')]:
            sources.setdefault(key,'fixed local default')
            c[key]=str(Path(c.get(key,default)).resolve())
        if a.log_dir is not None:
            log_root=a.log_dir;sources['log_dir']='CLI'
        else:
            log_root=Path(c.get('log_dir',R/'artifacts/p6'));sources.setdefault('log_dir','program default artifacts/p6')
        c['log_dir']=str(log_root.resolve())
        # Historical saved config.runtime fields are replaced with the actual child argv values.
        c['runtime']={'consume_steps':runtime['steps'],'overlap_steps':runtime['overlap'],'control_hz':runtime['hz'],'release_on_exit':runtime['release_on_exit']}
        for key,origin in [('consume_steps','n_action_steps'),('overlap_steps','overlap_steps'),('control_hz','control_hz'),('release_on_exit','release_on_exit')]:
            sources['runtime.'+key]=sources[origin]
        sources['_configuration_layers']=layers
        return c,runtime,sources,log_root
    except (OSError,ValueError,KeyError,TypeError) as exc:
        p.error(str(exc))


def main(argv=None, execute=None):
    p=parser();a=p.parse_args(argv)
    a._config_source='CLI' if a.config is not None else 'project default path'
    a.config=a.config if a.config is not None else R/'control/live_policy_config.json'
    a._mode_source='CLI' if a.mode is not None else 'default preflight'
    a.mode=a.mode or 'preflight'
    c,runtime,sources,log_root=resolve(a,p)
    job=log_root.resolve()/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);job.mkdir(parents=True)
    c['launch_options']={'config':str(a.config.resolve()),'print_command':a.print_command}
    sources['launch_options.config']=a._config_source
    sources['launch_options.print_command']='CLI' if a.print_command else 'program default'
    c['run_directory']=str(job);sources['run_directory']='derived unique directory under log_dir'
    layers=sources.pop('_configuration_layers')
    parameters=effective_parameters(c,sources)
    c['runtime_interface']={'effective':runtime,'sources':sources}
    (job/'config.json').write_text(json.dumps(c,indent=2))
    record={'effective_task_instruction':c['task_instruction'],'configuration_layers':layers,'effective_parameters':parameters,'effective':runtime,'effective_config':c,'sources':sources,'cli':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'checkpoint':c['checkpoint'],'tokenizer':c['tokenizer'],'log_dir':str(job),'provenance':provenance()}
    (job/'arguments.json').write_text(json.dumps(record,indent=2))
    (job/'runtime_metrics.json').write_text(json.dumps({'status':'CONFIG_RESOLVED_ONLY','hardware_opened':False,'goal_writes':0},indent=2))
    (job/'effective_parameters.json').write_text(json.dumps(parameters,ensure_ascii=False,indent=2))
    mode={'preflight':'PREFLIGHT','live':'SUPERVISED_LIVE'}[a.mode]
    control_python=R/'environments/jinnymo-so101/bin/python'
    if c.get('backend')=='official_openpi_jax_fp32':
        control_python=Path(c.get('control_python',R/'.venv_capture_lerobot044/bin/python'))
    cmd=[str(control_python),str(R/'control/live_policy.py'),'--mode',mode,'--consume-steps',str(runtime['steps']),'--overlap-steps',str(runtime['overlap']),'--control-hz',str(runtime['hz']),'--config',str(job/'config.json'),'--log-dir',str(job),'--task-instruction',c['task_instruction']]
    if runtime['release_on_exit']:cmd.append('--release-on-exit')
    (job/'command.txt').write_text(shlex.join(cmd)+'\n')
    display(c,runtime,sources);print('Run directory:',job,flush=True)
    print('Relative target caps are per-command limits, not mechanical speed/acceleration guarantees.',flush=True)
    blockers=live_blockers(c)
    print('LIVE technical blockers:', blockers, flush=True)
    if a.print_command:
        print(shlex.join(cmd));return job
    if a.mode=='live' and blockers:p.error('LIVE_BLOCKED: '+', '.join(blockers))
    os.chdir(R);os.environ.pop('SO101_MOTION_LIMITS',None);os.environ['PYTHONDONTWRITEBYTECODE']='1'
    (execute or os.execvp)('sg',['sg','dialout','-c',shlex.join(cmd)])
    return job

if __name__ == '__main__':
    main()
