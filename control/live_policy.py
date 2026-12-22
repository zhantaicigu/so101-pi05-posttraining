"""Formal SO101 entry: author async inference, bounded real feedback, group writer.
Importing this module does not parse arguments or construct a port/camera/model.
"""
import argparse
from pathlib import Path
import os,sys,time,json,threading,signal,fcntl,termios,subprocess,uuid
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R));sys.path.insert(0,str(R/'control'))
from policy_interface import resolve_task,confirm_supervised,reset_supervised_confirmation,provenance,display,effective_parameters
from policy_contract import validate_contract,live_blockers
from json_utils import dumps
from run_policy import remove_total_limits,wait_for_manual_exit
from joint_range import normalize_policy_metadata

def component_statistics(events):
    import numpy as np
    groups={}
    def add(k,v):groups.setdefault(k,[]).append(float(v))
    for e in events:
        if 'logging_s' in e:add('logging',e['logging_s'])
        if e.get('event') in ('group_sync_read','group_sync_write'):add(e['event'],e['seconds'])
        if e.get('event')=='model_prediction':
            for k,v in e['model_metrics'].items():add(k,v)
            for k in ['camera_save_s','prediction_save_s']:
                if k in e:add(k,e[k])
        if e.get('event')=='control_cycle':
            for k in ['state_s','camera_copy_s','chunk_fusion_s','boundary_wait_s']:
                add(k,e[k])
            for k in ['action_conversion_s','group_write_s']:
                if k in e['writer']:add(k,e['writer'][k])
    return {k:{'count':len(v),'mean_s':float(np.mean(v)),'P50_s':float(np.percentile(v,50)),'P95_s':float(np.percentile(v,95)),'P99_s':float(np.percentile(v,99))} for k,v in groups.items()}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['REVIEW','PREFLIGHT','LIVE_POLICY','SUPERVISED_LIVE'],default='REVIEW')
    p.add_argument('--config',default=str(R/'control/live_policy_config.json'))
    p.add_argument('--async-chunks',type=int);p.add_argument('--consume-steps',type=int);p.add_argument('--overlap-steps',type=int);p.add_argument('--control-hz',type=float)
    p.add_argument('--five-rounds',action='store_true');p.add_argument('--release-on-exit',action='store_true',default=None);p.add_argument('--task-instruction');p.add_argument('--log-dir',type=Path)
    a=p.parse_args(argv);reset_supervised_confirmation();c=json.loads(Path(a.config).read_text())
    for v,k in [(a.consume_steps,'n_action_steps'),(a.overlap_steps,'overlap_steps'),(a.control_hz,'control_hz'),(a.release_on_exit,'release_on_exit')]:
        if v is not None:c[k]=v
    normalize_policy_metadata(c)
    removed=remove_total_limits(c)
    if a.async_chunks is not None or a.five_rounds or removed:print('Deprecated total run limits ignored; LIVE runs until Ctrl+C or fault.',flush=True)
    c['task_instruction']=resolve_task(c,a.task_instruction)
    if type(c.get('control_hz')) not in (int,float) or not 0<c['control_hz']<float('inf'):p.error('positive finite control-hz required')
    c['max_control_cycle_s']=max(.2,3/c['control_hz'])
    if not 1<=c['n_action_steps']<=50 or not 0<=c['overlap_steps']<c['n_action_steps'] or not 0<c['control_hz']<float('inf'):p.error('INVALID_RUNTIME_BUDGET_OR_TIMING')
    if c.get('control_schema')!='AUTHOR_ASYNC_SYNC_V1':p.error('CONFIG_SCHEMA_REQUIRES_AUTHOR_ASYNC_SYNC_V1; use project defaults plus CLI or partial overlay')
    validate_contract(c);live=a.mode in ['LIVE_POLICY','SUPERVISED_LIVE']
    if c.get('relative_target_mode')!='bounded':p.error('FORMAL_GROUP_LOOP_REQUIRES_BOUNDED; author_compatible unit contract remains unconfirmed')
    if live and a.task_instruction is None:p.error('live requires explicit --task-instruction')
    if live and live_blockers(c):p.error(','.join(live_blockers(c)))
    out=a.log_dir or R/'artifacts/p6'/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);out.mkdir(parents=True,exist_ok=True)
    sources=c.get('runtime_interface',{}).get('sources',{}).copy()
    if not sources:
        def mark(value,prefix=''):
            if isinstance(value,dict):
                for k,v in value.items():mark(v,prefix+'.'+k if prefix else k)
            else:sources[prefix]='config: '+str(Path(a.config).resolve())
        mark(c)
    for value,key in [(a.consume_steps,'n_action_steps'),(a.overlap_steps,'overlap_steps'),(a.control_hz,'control_hz'),(a.release_on_exit,'release_on_exit'),(a.task_instruction,'task_instruction')]:
        if value is not None:
            if not c.get('runtime_interface'):sources[key]='direct CLI'
            else:sources.setdefault(key,'direct CLI')
    c['mode']='live' if live else a.mode.lower();sources['mode']='direct CLI mode '+a.mode;sources['max_control_cycle_s']='derived:max(0.2,3/hz)'
    runtime={'mode':c['mode'],'inferences':None,'steps':c['n_action_steps'],'overlap':c['overlap_steps'],'hz':c['control_hz'],'release_on_exit':c['release_on_exit']}
    display(c,runtime,sources)
    def save(name,value):(out/name).write_text(dumps(value,indent=2))
    save('runtime_metrics.json',{'status':'INITIALIZING_OR_REVIEW_ONLY','goal_group_sends':0,'hardware_opened':False});save('config.json',c);save('source_provenance.json',provenance());save('effective_parameters.json',effective_parameters(c,sources))
    if not (out/'command.txt').exists():
        import shlex
        (out/'command.txt').write_text(shlex.join([sys.executable,str(Path(__file__).resolve())]+(argv if argv is not None else sys.argv[1:]))+'\n')
    if not (out/'arguments.json').exists():save('arguments.json',{'direct_entry':vars(a),'effective':c})
    print('Task Instruction:',c['task_instruction'],flush=True)
    if a.mode=='REVIEW':save('review.json',{'hardware_opened':False,'mode':'REVIEW'});return
    if live:confirm_supervised(c['task_instruction'])
    # No model, cameras, SDK or PortHandler is constructed before onsite confirmation.
    stop=threading.Event();latest={};camera_errors=[];lock=threading.Lock();port=None;loop=None;cameras=None;video_recorder=None;model=None;fault_wait=False
    lockfile=open(R/'control/live_policy.lock','a+');fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stop_signal={'number':None}
    def request_stop(number,*_):
        stop_signal['number']=number;stop.set()
    signal.signal(signal.SIGINT,request_stop);signal.signal(signal.SIGTERM,request_stop)
    def stopped():return stop.is_set() or bool(camera_errors) or (R/'control/STOP').exists()
    logfile=(out/'events.jsonl').open('a');eventlock=threading.Lock();events=[]
    def record(e):
        with eventlock:
            if logfile.closed:return
            t=time.monotonic();events.append(e);logfile.write(dumps(e)+'\n');logfile.flush();e['logging_s']=time.monotonic()-t
    try:
        if stopped():raise RuntimeError('MANUAL_STOP' if stop_signal['number']==signal.SIGINT else 'STOP_BEFORE_INITIALIZATION')
        from camera_capture import CameraCapture
        def onframe(n,f,t):
            with lock:latest[n]=(f,t)
            if video_recorder is not None:video_recorder.submit(n,f,t)
        cameras=CameraCapture(c['camera_paths'],out/'camera_logs',onframe,lambda e:camera_errors.append(e));cameras.start()
        deadline=time.monotonic()+c['camera_startup_timeout_s']
        while len(latest)!=2:
            if stopped() and stop_signal['number']==signal.SIGINT:raise RuntimeError('MANUAL_STOP')
            if stopped() or time.monotonic()>deadline:raise RuntimeError('CAMERA_STARTUP_FAILED '+str(camera_errors))
            time.sleep(.01)
        from video_recorder import DualVideoRecorder
        video_recorder=DualVideoRecorder(out).start()
        with lock:video_seed=dict(latest)
        for name,(frame,stamp) in video_seed.items():video_recorder.submit(name,frame,stamp)
        print('Dual video recording:',out/'top_video.mp4',out/'wrist_video.mp4',flush=True)
        negotiated={}
        for name in c['camera_paths']:
            for line in (out/'camera_logs'/(name+'_capture.log')).read_text().splitlines():
                try:
                    item=json.loads(line)
                    if 'fourcc' in item:negotiated[name]=item;break
                except ValueError:pass
        save('camera_negotiated.json',negotiated);print('Negotiated camera properties:',dumps(negotiated),flush=True)
        def capture():
            with lock:return {n:(f.copy(),t) for n,(f,t) in latest.items()}
        if c.get('backend')=='official_openpi_jax_fp32':
            from posttrain_jax_runtime import PolicyRuntime
        else:
            from model_runtime import PolicyRuntime
        model=PolicyRuntime(c)
        if stopped():raise RuntimeError('MANUAL_STOP' if stop_signal['number']==signal.SIGINT else 'STOP_BEFORE_WARMUP')
        warm={'policy_state':[0.]*6,'frames':capture()};save('compile_warmup.json',model.warmup(warm))
        if stopped():raise RuntimeError('MANUAL_STOP' if stop_signal['number']==signal.SIGINT else 'STOP_BEFORE_MOTOR_INITIALIZATION')
        from motor_conversion import MotorConversion
        from sync_transport import GroupTransport,validate_packet
        from author_control_loop import AuthorControlLoop
        conv=MotorConversion(c)
        import scservo_sdk as sdk
        props=subprocess.check_output(['udevadm','info','-q','property','-n',c['port']],text=True)
        if not all(x in props.splitlines() for x in ['ID_PATH=pci-0000:80:14.0-usb-0:6:1.0','ID_VENDOR_ID=1a86','ID_MODEL_ID=7523']):raise RuntimeError('PORT_IDENTITY_MISMATCH')
        port=sdk.PortHandler(c['port'])
        if not port.openPort():raise RuntimeError('PORT_OPEN_FAILED')
        port.ser.exclusive=True;fcntl.ioctl(port.ser.fileno(),termios.TIOCEXCL)
        rawwrite=port.ser.write
        def guarded(packet):
            validate_packet(packet)
            b=bytes(packet)
            if b[4]==0x83 and (not live or stopped()):raise RuntimeError('NO_GROUP_WRITE_PERMISSION')
            return rawwrite(b)
        port.ser.write=guarded;proto=sdk.PacketHandler(0)
        bus=GroupTransport(sdk,port,proto,conv,c,record);bus.verify_limits()
        def predict(obs):
            started=time.monotonic();value=model.predict(obs)
            number=sum(e.get('event')=='model_prediction' for e in events)
            import numpy as np
            save_started=time.monotonic()
            prediction={'action':value,'policy_state':obs['policy_state']}
            if model.last_raw is not None:prediction['raw']=model.last_raw.float().cpu().numpy()
            np.savez(out/f'prediction_{number:04}.npz',**prediction)
            prediction_save_s=time.monotonic()-save_started;camera_save_started=time.monotonic()
            for n,(frame,stamp) in obs['frames'].items():
                import cv2
                cv2.imwrite(str(out/f'prediction_{number:04}_{n}.png'),frame)
            record({'event':'model_prediction','prediction_save_s':prediction_save_s,'camera_save_s':time.monotonic()-camera_save_started,'source_cycle':obs['source_cycle'],'source_times':{n:t for n,(_,t) in obs['frames'].items()},'model_metrics':model.last_metrics.copy(),'model_and_save_wall_s':time.monotonic()-started})
            return value
        loop=AuthorControlLoop(c,conv,bus,predict,capture,stopped,record,live)
        summary=loop.run();summary['component_statistics']=component_statistics(events);summary['mode']=a.mode;summary['status']='COMPLETED';save('runtime_metrics.json',summary)
    except BaseException as exc:
        result=loop.metrics() if loop else {'goal_group_sends':0}
        result['component_statistics']=component_statistics(events)
        user_interrupt=isinstance(exc,KeyboardInterrupt) or (str(exc)=='MANUAL_STOP' and stop_signal['number']==signal.SIGINT)
        fault_wait=live and c.get('keep_alive_on_fault',False) and isinstance(exc,Exception) and stop_signal['number'] is None
        result.update(status='INTERRUPTED_BY_USER' if user_interrupt else ('PAUSED_ON_FAULT' if fault_wait else 'STOPPED'),error=None if user_interrupt else str(exc),stop_reason='Ctrl+C' if user_interrupt else str(exc),camera_errors=camera_errors,goal_sending_active=False,waiting_for_ctrl_c=fault_wait)
        save('runtime_metrics.json',result)
        if user_interrupt:return
        if not fault_wait:raise
    finally:
        stop.set()
        if loop:loop.writer.stopped=True
        if port:port.closePort()
        if model is not None and hasattr(model,'close'):model.close()
        if cameras:
            try:cameras.close()
            finally:
                if video_recorder is not None:
                    video_result=video_recorder.close()
                    existing=json.loads((out/'runtime_metrics.json').read_text())
                    existing['video_recording']=video_result;save('runtime_metrics.json',existing)
                    print('Dual video recording finalized:',video_result['status'],flush=True)
            camera_runtime={}
            for name in c['camera_paths']:
                path=out/'camera_logs'/(name+'_capture.log');samples=[]
                if path.exists():
                    for line in path.read_text().splitlines():
                        try:
                            e=json.loads(line)
                            if e.get('metric')=='camera_capture':samples.append(e)
                        except ValueError:pass
                camera_runtime[name]={'frames_read':len(samples),'actual_fps':(len(samples)-1)/(samples[-1]['end']-samples[0]['end']) if len(samples)>1 else None,'capture_host_wall_s':[e['seconds'] for e in samples],'timestamp_kind':'read completion, not exposure'}
            save('camera_runtime.json',camera_runtime)
        reset_supervised_confirmation();logfile.close();fcntl.flock(lockfile,fcntl.LOCK_UN);lockfile.close()
    if fault_wait:
        result=json.loads((out/'runtime_metrics.json').read_text())
        print('\nPAUSED_ON_FAULT: '+result['error'],flush=True)
        print('已暂停发送运动目标，串口/相机/模型资源已关闭。程序保持运行；Ctrl+C退出。处理故障后需重新启动，不会自动恢复旧动作。',flush=True)
        number=wait_for_manual_exit(stop_signal)
        result=json.loads((out/'runtime_metrics.json').read_text())
        result.update(status='EXITED_BY_USER_AFTER_FAULT' if number==signal.SIGINT else 'EXITED_BY_SIGNAL_AFTER_FAULT',fault_reason=result['error'],stop_reason='Ctrl+C' if number==signal.SIGINT else 'signal '+str(number),waiting_for_ctrl_c=False,exit_signal=number)
        save('runtime_metrics.json',result)
        with (out/'events.jsonl').open('a') as stream:stream.write(dumps({'event':'manual_exit_after_fault','signal':number,'fault_reason':result['fault_reason'],'time':time.monotonic()})+'\n')

if __name__=='__main__':main()
