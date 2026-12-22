"""Model-domain checks only. UNKNOWN physical limits never become ticks/s."""
import numpy as np
def check_action(current,previous,dt,limits,previous_velocity=None):
 a=np.asarray(current);p=np.asarray(previous)
 if a.shape!=(6,) or p.shape!=(6,) or not np.isfinite(a).all() or not np.isfinite(p).all() or not np.isfinite(dt) or dt<=0:raise ValueError('INVALID_INPUT')
 v=(a-p)/dt;acc=None if previous_velocity is None else (v-np.asarray(previous_velocity))/dt
 checks={}
 for key,values in [('max_delta',np.abs(a-p)),('max_velocity',np.abs(v)),('max_acceleration',None if acc is None else np.abs(acc))]:
  bound=limits.get(key)
  checks[key]='UNKNOWN' if bound is None or values is None else ('PASS' if np.all(values<=np.asarray(bound)) else 'FAIL')
 low=limits.get('position_min');high=limits.get('position_max')
 checks['position']='UNKNOWN' if low is None or high is None else ('PASS' if np.all(a>=low) and np.all(a<=high) else 'FAIL')
 return {'checks':checks,'velocity_model_units_per_s':v.tolist(),'acceleration_model_units_per_s2':None if acc is None else acc.tolist(),'physical_mapping':'UNKNOWN','sent':False}
