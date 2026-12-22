"""Official LeRobot motor arithmetic on metadata only; never builds a serial bus."""
import json
from pathlib import Path
from types import SimpleNamespace
from lerobot.motors import Motor,MotorCalibration,MotorNormMode
from lerobot.motors.feetech.feetech import FeetechMotorsBus
from policy_contract import NAMES

class MotorConversion:
    def __init__(self,c):
        if c['axis_order']!=list(NAMES) or c['use_degrees'] is not True:raise ValueError('MOTOR_UNIT_OR_ORDER_MISMATCH')
        raw=json.loads(Path(c['calibration']).read_text())
        if set(raw)!=set(NAMES) or any(raw[n]['id']!=i for i,n in enumerate(NAMES,1)):raise ValueError('CALIBRATION_ID_MISMATCH')
        self.calibration={n:MotorCalibration(**raw[n]) for n in NAMES}
        self.meta=SimpleNamespace(calibration=self.calibration,apply_drive_mode=FeetechMotorsBus.apply_drive_mode,
            model_resolution_table=FeetechMotorsBus.model_resolution_table,model_encoding_table=FeetechMotorsBus.model_encoding_table,
            motors={n:Motor(i,'sts3215',MotorNormMode.RANGE_0_100 if i==6 else MotorNormMode.DEGREES) for i,n in enumerate(NAMES,1)},
            _id_to_name=lambda i:NAMES[i-1],_id_to_model=lambda i:'sts3215')
        self.limits={i:(raw[n]['range_min'],raw[n]['range_max']) for i,n in enumerate(NAMES,1)}
    def _normalize(self,x):return FeetechMotorsBus._normalize(self.meta,x)
    def _unnormalize(self,x):return FeetechMotorsBus._unnormalize(self.meta,x)
    def _encode_sign(self,key,x):return FeetechMotorsBus._encode_sign(self.meta,key,x)
    def _decode_sign(self,key,x):return FeetechMotorsBus._decode_sign(self.meta,key,x)
