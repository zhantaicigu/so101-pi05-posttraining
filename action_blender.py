"""Jinnymo boundary ramp; never averages matching indices of different chunks."""
import numpy as np
def blend_boundary(previous_last,new_chunk,overlap_steps):
 old=np.asarray(previous_last);new=np.asarray(new_chunk)
 if old.shape!=(6,) or (new.ndim!=2 or new.shape[1]!=6 or not 1<=len(new)<=50) or not np.isfinite(old).all() or not np.isfinite(new).all():raise ValueError('INVALID_ACTION')
 if not 0<=overlap_steps<len(new):raise ValueError('INVALID_OVERLAP')
 out=new.copy()
 for i in range(overlap_steps):
  w=(i+1)/(overlap_steps+1);out[i]=old*(1-w)+new[i]*w
 return out
