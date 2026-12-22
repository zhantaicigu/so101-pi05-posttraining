"""Run duration policy only; does not change Chunk scheduling or model inference."""
import math
import time

LEGACY_TOTAL_LIMIT_KEYS=('inferences','control_cycles','live_cycles')

def remove_total_limits(config):
    """Persist no finite experimental budgets, even when using old experiment JSONs."""
    removed={k:config.pop(k) for k in LEGACY_TOTAL_LIMIT_KEYS if k in config}
    runtime=config.get('runtime')
    if isinstance(runtime,dict):
        for key in ('async_chunks','inferences','control_cycles','live_cycles'):
            if key in runtime:removed['runtime.'+key]=runtime.pop(key)
    return removed

def chunk_runtime_config(config):
    # The existing manager requires a numeric budget in _launch. Mathematical
    # infinity explicitly means unbounded; no arbitrarily large finite count.
    # This copy is INTERNAL ONLY, never serialized as invalid JSON Infinity.
    return {**config,'inferences':math.inf}


def wait_for_manual_exit(stop_signal,sleep=time.sleep):
    """Keep a faulted process visible after its motor/model resources close.

    This function never reads feedback, resumes a chunk, or sends a goal.
    Signal handlers installed by the formal entry set stop_signal['number'].
    """
    while stop_signal['number'] is None:
        sleep(.2)
    return stop_signal['number']
