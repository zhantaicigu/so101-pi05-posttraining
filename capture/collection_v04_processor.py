"""Project-local official Processor extension. Importing never accesses hardware."""
import math
from lerobot.processor.core import TransitionKey
from lerobot.processor.pipeline import RobotActionProcessorStep
from lerobot.robots.utils import ensure_safe_goal_position
NAMES=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
CAPS={n+'.pos':(12.0 if n=='gripper' else 7.5) for n in NAMES}
class BoundedCollectionAction(RobotActionProcessorStep):
    def __init__(self,calibration):
        self.bounds={}
        for n in NAMES:
            c=calibration[n]
            self.bounds[n+'.pos']=(0.,100.) if n=='gripper' else (-(c['range_max']-c['range_min'])*180/4095,(c['range_max']-c['range_min'])*180/4095)
    def transform_features(self,features):return features
    def action(self,action):
        obs=self.transition[TransitionKey.OBSERVATION]
        if set(action)!=set(CAPS):raise ValueError('Incomplete/extra action joints')
        targets={}
        for key in CAPS:
            target=float(action[key]);present=float(obs[key]);lo,hi=self.bounds[key]
            if not all(math.isfinite(v) for v in [target,present]):raise ValueError('Nonfinite action/state')
            if not lo-1e-5<=present<=hi+1e-5:
                raise ValueError(f'Follower state outside calibrated range: {key}; observed={present:.6f}, allowed=[{lo:.6f}, {hi:.6f}]. Stop recording and return joint inside calibrated range; no action sent by this processor.')
            targets[key]=(max(lo,min(hi,target)),present)
        return ensure_safe_goal_position(targets,CAPS)
