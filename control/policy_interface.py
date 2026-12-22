"""Hardware-free task resolution and launch configuration provenance."""
import hashlib
import contextvars
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SUPERVISED_CONFIRMED = contextvars.ContextVar('so101_supervised_confirmed', default=False)

def supervised_confirmed():
    return _SUPERVISED_CONFIRMED.get() is True

def reset_supervised_confirmation():
    _SUPERVISED_CONFIRMED.set(False)

DEFAULT_TASK = 'Pick up the green cube block and put it inside the white cup.'

def resolve_task(config, override=None):
    task = override if override is not None else config.get('task_instruction', DEFAULT_TASK)
    if not isinstance(task, str) or not task.strip():
        raise ValueError('task_instruction must be a non-empty string')
    return task  # Preserve every character; never strip or rewrite user text.

def confirm_supervised(task, reader=None):
    reset_supervised_confirmation()
    print('Task Instruction:', task, flush=True)
    if (reader or input)('Supervised policy run. Press Enter to start (or type START_SUPERVISED): ') not in ('', 'START_SUPERVISED'):
        raise SystemExit('Not started')
    _SUPERVISED_CONFIRMED.set(True)

def provenance():
    paths = sorted((ROOT/'control').glob('*.py'))
    return {'sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'scope': 'Published deployment modules; third-party revisions are recorded in environments/upstream_commits.json'}


def display(config, runtime, sources=None):
    sources=sources if sources is not None else config.get('runtime_interface',{}).get('sources',{})
    fields = [
        ('Mode', runtime['mode']), ('Relative Target Mode', config.get('relative_target_mode','bounded')),
        ('Serial Feedback Mode', config.get('serial_feedback_mode','sequential')),
        ('Reuse Cycle Feedback', config.get('reuse_cycle_feedback',False)),
        ('LIVE Stop Policy', 'Ctrl+C exits; fault pauses goals and keeps process alive' if config.get('keep_alive_on_fault',False) else 'Ctrl+C or fault; no total cycle/inference limit'), ('Flow Matching Steps', config.get('flow_matching_steps')),
        ('Action Quant Ratio', config.get('action_quant_ratio',1)), ('Task Instruction', config['task_instruction']),
        ('Checkpoint', config['checkpoint']), ('Tokenizer', config['tokenizer']),
        ('Top Camera', config['camera_paths']['top']), ('Wrist Camera', config['camera_paths']['wrist']),
        ('Inference Total Limit', 'NONE'), ('Steps', runtime['steps']),
        ('Overlap', runtime['overlap']), ('Control Hz', runtime['hz']),
        ('Joint Max Relative Target (degrees/command)', ({k:v for k,v in config['max_relative_target'].items() if k!='gripper.pos'} if config.get('relative_target_mode','bounded')=='bounded' else 'INACTIVE (saved bounded values retained)')),
        ('Gripper Max Relative Target (percentage points/command)', config['max_relative_target']['gripper.pos'] if config.get('relative_target_mode','bounded')=='bounded' else 'INACTIVE (saved bounded value retained)'),
        ('Chunk Max Age (s)', config['max_chunk_input_age_s']),
        ('Legacy No Progress Timeout (s; inactive)', config['no_progress_timeout_s']),
        ('Legacy Tracking Timeout (s; inactive)', config['feedback_tracking_timeout_s']),
        ('Calibration', config['calibration']), ('Release On Exit', runtime['release_on_exit']),
        ('Arm Position Range Policy',config.get('arm_range_policy','calibrated')),
        ('Gripper Minimum Target (%)',config.get('gripper_min_percent',0.0)),
        ('Gripper Minimum Target (ticks)',config.get('gripper_min_position_ticks','derived from calibration')),
    ]
    print('========== EFFECTIVE POLICY CONFIG ==========', flush=True)
    for name, value in fields:
        print(f'{name}: {value}', flush=True)
    print('=============================================', flush=True)
    print('========== ALL EFFECTIVE PARAMETERS / SOURCES ==========',flush=True)
    for item in effective_parameters(config,sources):
        print(item['parameter']+' = '+json.dumps(item['value'],ensure_ascii=False)+'  [source: '+item['source']+']',flush=True)
    print('========================================================',flush=True)


def effective_parameters(config,sources):
    """Canonical effective config leaves, excluding provenance metadata itself."""
    result=[]
    def visit(value,prefix=''):
        if isinstance(value,dict):
            for key in sorted(value):
                if not prefix and key=='runtime_interface':continue
                visit(value[key],prefix+'.'+key if prefix else key)
        else:
            source=sources.get(prefix)
            parent=prefix
            while source is None and '.' in parent:
                parent=parent.rsplit('.',1)[0];source=sources.get(parent)
            result.append({'parameter':prefix,'value':value,'source':source or 'resolved metadata/default'})
    visit(config)
    return result
