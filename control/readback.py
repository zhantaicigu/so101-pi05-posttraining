"""Sequential read-only feedback with verified, session-local static-limit cache.
Never constructs/connects/configures a motor. Group reads are implemented separately in sync_transport.
Formal policy fallback uses validate_torque=False: Torque is diagnostic only.
"""
import math
import time

class FeetechReadback:
    def __init__(self, protocol, port, record, clock=time.monotonic, *,
                 expected_limits=None, cache_limits=False, timing=None, validate_torque=True):
        self.protocol,self.port,self.record,self.clock=protocol,port,record,clock
        self.timing=timing;self.cache_limits=cache_limits;self.validate_torque=validate_torque
        self.expected_limits=dict(expected_limits) if expected_limits is not None else None;self.limits={};self.faulted=False

    def invalidate_limits(self):
        self.limits.clear()

    def set_expected_limits(self, expected):
        if self.expected_limits!=expected:
            self.invalidate_limits();self.expected_limits=expected

    def block(self, mid, address, length):
        if self.faulted:raise RuntimeError('READBACK_LATCHED')
        start=self.clock()
        try:data,comm,error=self.protocol.readTxRx(self.port,mid,address,length)
        except Exception:
            self.faulted=True;self.invalidate_limits();raise
        end=self.clock()
        if self.timing:self.timing.record('feedback_read',start,end,axis_id=mid,address=address,length=length)
        if comm or error or len(data)!=length or any(type(b) is not int or not 0<=b<=255 for b in data):
            self.invalidate_limits();self.faulted=True
            event={'stage':'read_failure','id':mid,'address':address,'length':length,
                   'comm':comm,'device_error':error,'raw':list(data),'start':start,'end':end}
            self.record(event);raise RuntimeError('READ_COMM '+str(event))
        return data

    def snapshot(self, ids=range(1,7), include_limits=True, refresh_limits=False):
        ids=tuple(ids)
        if not ids or len(set(ids))!=len(ids) or any(type(i) is not int or not 1<=i<=6 for i in ids):
            raise ValueError('INVALID_READ_IDS')
        start=self.clock()
        s={'position':{},'torque':{},'min':{},'max':{},'sample_times':{},'raw_blocks':{},
           'comm':{},'device_error':{},'start':start,'limit_source':{}}
        for mid in ids:
            b=self.block(mid,40,18)
            s['torque'][mid]=b[0];s['position'][mid]=b[16]|(b[17]<<8)
            s['sample_times'][mid]=self.clock();s['raw_blocks'][mid]={'40:18':list(b)}
            s['comm'][mid]=0;s['device_error'][mid]=0
            if (self.validate_torque and s['torque'][mid] not in (0,1)) or not 0<=s['position'][mid]<=4095:
                self.faulted=True;self.invalidate_limits();raise RuntimeError('INVALID_FEEDBACK_VALUE')
            if include_limits:
                if refresh_limits or not self.cache_limits or mid not in self.limits:
                    data=self.block(mid,9,4);lo=data[0]|(data[1]<<8);hi=data[2]|(data[3]<<8)
                    if not 0<=lo<hi<=4095 or (self.expected_limits is not None and self.expected_limits.get(mid)!=(lo,hi)):
                        self.faulted=True;self.invalidate_limits();raise RuntimeError('HARDWARE_LIMIT_CALIBRATION_MISMATCH')
                    self.limits[mid]=(lo,hi);s['raw_blocks'][mid]['9:4']=list(data);s['limit_source'][mid]='hardware_verified'
                else:s['limit_source'][mid]='verified_session_cache'
                s['min'][mid],s['max'][mid]=self.limits[mid]
            elif mid in self.limits:
                s['min'][mid],s['max'][mid]=self.limits[mid]
                s['limit_source'][mid]='verified_session_cache'
        s['end']=self.clock();self.record(s)
        if s['end']-start>.2:
            self.faulted=True;self.invalidate_limits();raise RuntimeError('READ_TIMEOUT')
        return s


def reusable_snapshot(snapshot, now, goal_revision, cached_revision, max_age):
    """Only reuse complete previous end-of-cycle data with unchanged accepted Goals."""
    if snapshot is None or goal_revision!=cached_revision:return False
    ids=set(range(1,7))
    if any(set(snapshot.get(k,{}))!=ids for k in ('position','torque','sample_times','min','max','comm','device_error')):return False
    return all(math.isfinite(snapshot['sample_times'][i]) and 0<=now-snapshot['sample_times'][i]<=max_age
               and snapshot['comm'][i]==0 and snapshot['device_error'][i]==0 and snapshot['torque'][i] in (0,1)
               and snapshot['min'][i]<=snapshot['position'][i]<=snapshot['max'][i] for i in ids)
