"""Checked Feetech GroupSyncRead/Write. Constructor does not open any port.
SDK GroupSyncRead is subclassed locally to retain per-ID errors and timestamps.
No ACK is fabricated for broadcast GroupSyncWrite. No write fallback/retries.
"""
import contextvars
import math
import time
from readback import FeetechReadback
from joint_range import within_range,excess_ticks,allowed_excess,arm_range_policy
from gripper_limits import gripper_minimum
IDS=tuple(range(1,7))
GROUP_GOAL=contextvars.ContextVar('so101_group_goal',default=None)
RELEASE_ID=contextvars.ContextVar('so101_release_id',default=None)

class SyncCommunicationError(RuntimeError):pass

def checked_reader(sdk,port,protocol,address,length,clock=time.monotonic):
    class CheckedGroupSyncRead(sdk.GroupSyncRead):
        def txRxPacket(self):
            self.last_result=False;self.status={};self.sample_times={}
            # Remove prior payloads before every real bus request.
            for mid in self.data_dict:self.data_dict[mid]=[]
            return super().txRxPacket()
        def rxPacket(self):
            self.last_result=False
            for mid in IDS:
                data,comm,error=self.ph.readRx(self.port,mid,self.data_length)
                self.sample_times[mid]=clock();self.status[mid]={'comm':comm,'device_error':error}
                if comm!=sdk.COMM_SUCCESS or error or len(data)!=self.data_length or any(type(v) is not int or not 0<=v<=255 for v in data):
                    return comm if comm!=sdk.COMM_SUCCESS else getattr(sdk,'COMM_RX_CORRUPT',-3002)
                self.data_dict[mid]=list(data)
            self.last_result=True
            return sdk.COMM_SUCCESS
        def isAvailable(self,*a):return self.last_result and super().isAvailable(*a)
    reader=CheckedGroupSyncRead(port,protocol,address,length)
    for mid in IDS:
        if not reader.addParam(mid):raise SyncCommunicationError('GROUP_READ_PARAM_FAILURE')
    return reader

class GroupTransport:
    def __init__(self,sdk,port,protocol,conversion,config,record=lambda e:None,clock=time.monotonic):
        self.sdk,self.port,self.protocol,self.conversion,self.c=sdk,port,protocol,conversion,config
        self.record,self.clock=record,clock;self.stopped=False;self.generation=0;self.limits_verified=False
        self.group_read_mode=config['serial_feedback_mode']=='group_sync_read'
        self.reader=checked_reader(sdk,port,protocol,40,18,clock) if self.group_read_mode else None
        self.limit_reader=checked_reader(sdk,port,protocol,9,4,clock) if self.group_read_mode else None
        self.group_writer=sdk.GroupSyncWrite(port,protocol,42,2)
        self.fallback=None if self.group_read_mode else FeetechReadback(protocol,port,record,clock=clock,
            expected_limits=conversion.limits,cache_limits=config['serial_feedback_mode']=='cached_limits',validate_torque=False)

    def _group(self,reader,name):
        if self.stopped:raise SyncCommunicationError('TRANSPORT_LATCHED')
        start=self.clock()
        try:
            comm=reader.txRxPacket();end=self.clock()
            if comm!=self.sdk.COMM_SUCCESS or not reader.last_result or set(reader.data_dict)!=set(IDS) or set(reader.status)!=set(IDS):
                raise SyncCommunicationError('GROUP_READ_INCOMPLETE_OR_COMM_ERROR')
            for mid in IDS:
                if not reader.isAvailable(mid,reader.start_address,reader.data_length):raise SyncCommunicationError('GROUP_READ_MISSING_ID '+str(mid))
                t=reader.sample_times[mid]
                if not math.isfinite(t) or not start<=t<=end or end-t>.2:raise SyncCommunicationError('GROUP_FEEDBACK_STALE')
            if end-start>.2:raise SyncCommunicationError('GROUP_READ_TIMEOUT')
            self.record({'event':name,'start':start,'end':end,'seconds':end-start,'SDK_result':comm,
                         'per_id_status':reader.status,'sample_times':reader.sample_times})
            return start,end
        except Exception as exc:
            self.stopped=True;self.record({'event':'communication_fault','operation':name,'error':str(exc),'time':self.clock(),'per_id_status':getattr(reader,'status',{}),'sample_times':getattr(reader,'sample_times',{}),'returned_lengths':{i:len(b) for i,b in reader.data_dict.items()}});raise

    def verify_limits(self):
        if self.group_read_mode:
            self._group(self.limit_reader,'group_sync_read_limits')
            actual={i:(self.limit_reader.data_dict[i][0]|self.limit_reader.data_dict[i][1]<<8,
                       self.limit_reader.data_dict[i][2]|self.limit_reader.data_dict[i][3]<<8) for i in IDS}
        else:
            s=self.fallback.snapshot();actual={i:(s['min'][i],s['max'][i]) for i in IDS}
        if actual!=self.conversion.limits:
            self.stopped=True;raise SyncCommunicationError('CALIBRATION_HARDWARE_LIMIT_MISMATCH')
        self.limits_verified=True
        return actual

    def snapshot(self):
        if self.stopped:raise SyncCommunicationError('TRANSPORT_LATCHED')
        if not self.limits_verified:raise SyncCommunicationError('LIMITS_NOT_VERIFIED')
        try:
            if self.group_read_mode:
                start,end=self._group(self.reader,'group_sync_read')
                s={'position':{},'torque':{},'sample_times':dict(self.reader.sample_times),'start':start,'end':end,
                   'comm':{},'device_error':{},'raw_blocks':{}}
                for mid in IDS:
                    b=self.reader.data_dict[mid];s['position'][mid]=b[16]|b[17]<<8;s['torque'][mid]=b[0]
                    s['comm'][mid]=self.reader.status[mid]['comm'];s['device_error'][mid]=self.reader.status[mid]['device_error']
                    s['raw_blocks'][mid]={'40:18':b.copy()}
            else:s=self.fallback.snapshot()
            self.generation+=1;s['generation']=self.generation;s['feedback_mode']=self.c['serial_feedback_mode']
            s['min']={i:self.conversion.limits[i][0] for i in IDS};s['max']={i:self.conversion.limits[i][1] for i in IDS}
            for i in IDS:
                if not within_range(self.c,i,s['position'][i],self.conversion.limits[i]):raise SyncCommunicationError(f'INVALID_GROUP_FEEDBACK_VALUE ID={i} position={s["position"][i]} torque={s["torque"][i]}')
            s['boundary_excess_ticks']={i:excess_ticks(s['position'][i],self.conversion.limits[i]) for i in IDS}
            s['arm_range_policy']=arm_range_policy(self.c)
            s['arm_calibration_range_enforced']=arm_range_policy(self.c)=='calibrated'
            s['allowed_boundary_excess_ticks']={i:allowed_excess(self.c,i) for i in IDS}
            self.record({'event':'feedback_snapshot',**s});return s
        except Exception as exc:
            self.stopped=True;self.record({'event':'feedback_fault','error':str(exc),'snapshot':locals().get('s'),'time':self.clock()});raise

    def write_group(self,encoded):
        if self.stopped:raise SyncCommunicationError('TRANSPORT_LATCHED')
        if set(encoded)!=set(IDS) or GROUP_GOAL.get()!=tuple(encoded[i] for i in IDS):raise SyncCommunicationError('GROUP_WRITE_PERMISSION_MISSING')
        start=self.clock();self.group_writer.clearParam()
        try:
            for i in IDS:
                value=encoded[i]
                if not within_range(self.c,i,value,self.conversion.limits[i]):raise SyncCommunicationError('GROUP_GOAL_RANGE')
            minimum=gripper_minimum(self.c,self.conversion.limits[6])
            if encoded[6]<minimum['position_ticks']:raise SyncCommunicationError('GROUP_GOAL_BELOW_GRIPPER_MINIMUM')
            for i in IDS:
                if not self.group_writer.addParam(i,[encoded[i]&255,(encoded[i]>>8)&255]):raise SyncCommunicationError('GROUP_WRITE_PARAM_ERROR')
            comm=self.group_writer.txPacket();end=self.clock()
            self.record({'event':'group_sync_write','start':start,'end':end,'seconds':end-start,'SDK_result':comm,
                         'goals':encoded,'boundary_excess_ticks':{i:excess_ticks(encoded[i],self.conversion.limits[i]) for i in IDS},'per_axis_ACK':None,'physical_execution_confirmed':False})
            if comm!=self.sdk.COMM_SUCCESS:raise SyncCommunicationError('GROUP_WRITE_COMM_ERROR')
            return {'SDK_result':comm,'time':end,'per_axis_ACK':None,'physical_execution_confirmed':False}
        except Exception as exc:
            self.stopped=True;self.record({'event':'group_write_fault','error':str(exc),'goals':encoded,'axis_ACKs':None,'time':self.clock()});raise
        finally:self.group_writer.clearParam()


def validate_packet(packet,release_enabled=False):
    """Packet gate for the one official port; rejects Torque enable and EEPROM writes."""
    b=bytes(packet)
    if len(b)<6 or b[:2]!=b'\xff\xff' or b[3]!=len(b)-4 or sum(b[2:])%256!=255:raise RuntimeError('SERIAL_PACKET_INVALID')
    if b[2]==254 and b[4]==0x82 and len(b)==14 and (b[5],b[6]) in [(40,18),(9,4)] and tuple(b[7:-1])==IDS:return
    if b[2] in IDS and b[4]==2 and len(b)==8 and (b[5],b[6]) in [(40,18),(9,4),(40,1),(56,2)]:return
    if b[2]==254 and b[4]==0x83 and len(b)==26 and (b[5],b[6])==(42,2):
        chunks=[b[j:j+3] for j in range(7,len(b)-1,3)]
        if tuple(x[0] for x in chunks)==IDS and GROUP_GOAL.get()==tuple(x[1]|x[2]<<8 for x in chunks):return
    if release_enabled and b[2] in IDS and b[4]==3 and len(b)==8 and b[5:7]==bytes([40,0]) and RELEASE_ID.get()==b[2]:return
    raise RuntimeError('SERIAL_PACKET_REFUSED')
