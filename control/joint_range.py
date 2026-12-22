"""Position admission policy; never changes calibration or servo registers.

calibrated: retain recorded ranges and the optional fixed ID3 tolerance.
servo_hardware: arm IDs1..5 use the absolute 0..4095 encoder domain, leaving
position limits to the servo. Gripper bounds and its closing floor stay active.
"""
ELBOW_ID=3
MAX_ELBOW_EXCESS_TICKS=4

def arm_range_policy(config):
    value=config.get('arm_range_policy','calibrated')
    if value not in ('calibrated','servo_hardware'):raise ValueError('INVALID_ARM_RANGE_POLICY')
    return value

def allowed_excess(config,mid):
    value=config.get('elbow_boundary_excess_ticks',0)
    if type(value) is not int or not 0<=value<=MAX_ELBOW_EXCESS_TICKS:
        raise ValueError('ELBOW_BOUNDARY_EXCESS_MUST_BE_INTEGER_0_TO_4_TICKS')
    return value if mid==ELBOW_ID and arm_range_policy(config)=='calibrated' else 0

def excess_ticks(value,limits):
    lo,hi=limits
    return max(lo-value,0,value-hi)

def within_range(config,mid,value,limits):
    if type(value) is not int or not 0<=value<=4095:return False
    if arm_range_policy(config)=='servo_hardware' and mid in (1,2,3,4,5):return True
    return excess_ticks(value,limits)<=allowed_excess(config,mid)

def normalize_policy_metadata(config):
    margin=allowed_excess(config,ELBOW_ID)
    if arm_range_policy(config)=='servo_hardware':
        config['boundary_policy']='ARM_ENCODER_DOMAIN_SERVO_HARDWARE_LIMITS'
        config['boundary_projection_scope']='IDs1..5: admit valid encoder positions 0..4095 without rejecting calibration-range excess; servo position registers unchanged; gripper calibration bounds and closing floor retained'
    else:
        config['boundary_policy']='ALLOW_ELBOW_EXCESS_LT_5_TICKS' if margin else 'STRICT_CALIBRATED_RANGE'
        config['boundary_projection_scope']='ID3 only: retain target up to configured 0..4 ticks outside original calibrated range; no projection, no cumulative expansion, no register or calibration writes'
    config.pop('max_boundary_projection_ticks',None)
