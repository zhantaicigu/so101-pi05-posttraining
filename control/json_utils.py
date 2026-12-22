"""JSON serialization for actual controller diagnostics; unknown types still fail."""
import json
from pathlib import Path
import numpy as np

def json_default(value):
 if isinstance(value,np.ndarray):return value.tolist()
 if isinstance(value,np.generic):return value.item()
 if isinstance(value,Path):return str(value)
 # Avoid importing torch for launcher/serialization-only tests.
 if type(value).__module__.startswith('torch') and hasattr(value,'detach'):
  return value.detach().cpu().tolist()
 raise TypeError('Unsupported log value: '+type(value).__name__)
def dumps(value,**kwargs):
 return json.dumps(value,default=json_default,allow_nan=False,**kwargs)
