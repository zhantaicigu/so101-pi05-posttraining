"""Software gripper closing floor in the existing calibrated 0..100 units.

This does not change servo registers, calibration, or dataset normalization.
The current SO101 gripper opens toward larger encoder positions.
"""
import math


def gripper_minimum(config,limits):
    percent=config.get('gripper_min_percent',0.0)
    if type(percent) not in (int,float) or not math.isfinite(percent) or not 0<=percent<=100:
        raise ValueError('GRIPPER_MIN_PERCENT_REQUIRES_0_TO_100')
    lo,hi=limits
    if type(lo) is not int or type(hi) is not int or not 0<=lo<hi<=4095:
        raise ValueError('GRIPPER_CALIBRATED_RANGE_INVALID')
    ticks=math.ceil(lo+(hi-lo)*percent/100.0)
    saved=config.get('gripper_min_position_ticks',ticks)
    if type(saved) is not int or saved!=ticks:
        raise ValueError(f'GRIPPER_MIN_TICKS_MISMATCH configured={saved} expected={ticks}')
    return {'requested_percent':float(percent),'position_ticks':ticks,
            'effective_percent':(ticks-lo)*100.0/(hi-lo)}
