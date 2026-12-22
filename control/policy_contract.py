"""Fail-closed checks shared by launcher, direct entry and Writer."""
import json
import math
from pathlib import Path
from joint_range import allowed_excess,arm_range_policy
from gripper_limits import gripper_minimum
NAMES=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
ROOT=Path(__file__).resolve().parents[1]

def validate_contract(c):
    allowed_excess(c,3)
    arm_range_policy(c)
    if type(c.get('keep_alive_on_fault',False)) is not bool:raise ValueError('INVALID_KEEP_ALIVE_ON_FAULT')
    if c.get('release_on_exit',False) is not False:
        raise ValueError('TORQUE_EXTERNAL_MANAGEMENT: automatic release is unsupported; use --no-release-on-exit and the independent release_so101.sh')
    if c.get('axis_order')!=list(NAMES):raise ValueError('AXIS_ORDER_MISMATCH')
    if c.get('use_degrees') is not True:raise ValueError('CURRENT_SCHEMA_REQUIRES_DEGREES')
    if c.get('gripper_mode')!='RANGE_0_100':raise ValueError('GRIPPER_UNIT_MISMATCH')
    if 'gripper_min_percent' in c or 'gripper_min_position_ticks' in c:
        gripper=json.loads(Path(c['calibration']).read_text())['gripper']
        gripper_minimum(c,(gripper['range_min'],gripper['range_max']))
    if c.get('backend')=='official_openpi_jax_fp32':
        if c.get('normalization')!='train-only q01/q99 exactly once':raise ValueError('NORMALIZATION_CONTRACT_MISMATCH')
        if c.get('state_conditioning')!='pi05_discrete_state_tokens':raise ValueError('JAX_PI05_STATE_CONTRACT_MISMATCH')
        if not (Path(c['checkpoint'])/'manifest.json').is_file():raise ValueError('JAX_CHECKPOINT_MANIFEST_MISSING')
        if not Path(c.get('jax_worker','')).is_file():raise ValueError('JAX_WORKER_MISSING')
        if c.get('jax_worker_protocol')=='config_v1':
            if c.get('compile_model') is not True:raise ValueError('POSTTRAIN_JAX_REQUIRES_COMPILE_MODEL')
            for key in ('control_python','jax_python'):
                if not Path(c.get(key,'')).is_file():raise ValueError('POSTTRAIN_EXECUTABLE_MISSING '+key)
    elif c.get('normalization')!='checkpoint MEAN_STD exactly once':raise ValueError('NORMALIZATION_CONTRACT_MISMATCH')
    if c.get('relative_target_mode','bounded') not in ('bounded','author_compatible'):raise ValueError('INVALID_RELATIVE_TARGET_MODE')
    if c.get('serial_feedback_mode','sequential') not in ('sequential','cached_limits','group_sync_read'):raise ValueError('INVALID_SERIAL_FEEDBACK_MODE')
    if type(c.get('action_quant_ratio',1)) is not int or c.get('action_quant_ratio',1)!=1:raise ValueError('ONLY_ACTION_QUANT_RATIO_1_SUPPORTED')

    if type(c.get('reuse_cycle_feedback',False)) is not bool:raise ValueError('INVALID_FEEDBACK_REUSE')
    if type(c.get('flow_matching_steps',15)) is not int or c.get('flow_matching_steps',15)<1:raise ValueError('INVALID_FLOW_MATCHING_STEPS')
    for field in ('feedback_max_error_ticks','feedback_direction_tolerance_ticks','no_progress_min_error_ticks'):
        values=c.get(field,[])
        if not isinstance(values,list) or len(values)!=6 or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in values):
            raise ValueError('INVALID_'+field.upper())
    for field in ('feedback_tracking_timeout_s','no_progress_timeout_s','no_progress_position_tolerance_ticks','max_chunk_input_age_s'):
        v=c.get(field)
        if type(v) not in (int,float) or not math.isfinite(v) or v<=0:raise ValueError('INVALID_'+field.upper())
    if c.get('control_schema')=='AUTHOR_ASYNC_SYNC_V1':
        if c.get('tracking_policy')!='DISABLED_AUTHOR_FLOW' or c.get('no_progress_policy')!='DISABLED_AUTHOR_FLOW':raise ValueError('LEGACY_MONITORS_MUST_BE_EXPLICITLY_DISABLED')
        if c.get('compile_mode','default')!='default':raise ValueError('ONLY_PRECISION_COMPATIBLE_DEFAULT_COMPILE_MODE_SUPPORTED')
        if type(c.get('busy_wait')) is not bool:raise ValueError('INVALID_BUSY_WAIT')
        if c.get('camera_format')!={'backend':'OpenCV/V4L2','fourcc':'MJPG','width':640,'height':480,'fps':30}:raise ValueError('FIXED_CAMERA_FORMAT_REQUIRED')
        if c.get('goal_write_mode')!='group_sync_write':raise ValueError('GROUP_WRITE_REQUIRED')
        if c.get('relative_target_mode')=='bounded':
            expected={n+'.pos':8. if n=='gripper' else 5. for n in NAMES}
            if c.get('max_relative_target')!=expected:raise ValueError('AUTHOR_BOUNDED_REQUIRES_5_DEGREES_8_POINTS')
        if c.get('reuse_cycle_feedback'):raise ValueError('NEW_ARCHITECTURE_REQUIRES_FRESH_FEEDBACK')
        if type(c.get('compile_model')) is not bool:raise ValueError('INVALID_COMPILE_BOOLEAN')
        if type(c.get('compile_warmup_iterations')) is not int or c['compile_warmup_iterations']<1:raise ValueError('INVALID_COMPILE_WARMUP')
        if c.get('device')!='cuda' or c.get('chunk_size')!=50:raise ValueError('MODEL_SHAPE_OR_DEVICE')
        for field in ('chunk_boundary_timeout_s','chunk_execution_timeout_s'):
            v=c.get(field)
            if type(v) not in (float,int) or not math.isfinite(v) or v<=0:raise ValueError('INVALID_'+field)
        if c['chunk_execution_timeout_s']<c['max_chunk_input_age_s']:raise ValueError('EXECUTION_DEADLINE_BELOW_ACTIVATION_AGE')

def live_blockers(c):
    validate_contract(c)
    blockers=[]
    # Only technical preconditions belong here; no approval files or parameter scopes.
    if c.get('relative_target_mode','bounded')=='author_compatible':
        try:
            u=json.loads((ROOT/'artifacts/action_unit_audit/results.json').read_text())
            unit_ok=u.get('status')=='UNIT_CONTRACT_CONFIRMED' and u.get('current_use_degrees')==c['use_degrees'] and u.get('names')==list(NAMES) and bool(u.get('verified_training_unit_evidence'))
        except (OSError,ValueError):unit_ok=False
        if not unit_ok:blockers.append('AUTHOR_COMPATIBLE_REQUIRES_CONFIRMED_STATE_AND_ACTION_UNITS')
    return blockers
