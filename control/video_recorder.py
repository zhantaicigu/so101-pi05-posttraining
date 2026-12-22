"""Asynchronous dual BGR video logging; never opens a camera, model or motor.
30fps is the media timeline, NOT a claim about camera acquisition frequency.
Per-output-frame CSV distinguishes real captured frames, repeats and initial gaps.
"""
import csv
import json
import math
from pathlib import Path
import queue
import threading
import time
import cv2
import numpy as np

class DualVideoRecorder:
    NAMES=('top','wrist')
    def __init__(self,directory,fps=30.,queue_size=32,clock=time.monotonic):
        self.directory=Path(directory);self.fps=fps;self.clock=clock
        self.directory.mkdir(parents=True,exist_ok=True)
        self.started_at=None;self.ended_at=None;self.accepting=False;self.closed=False
        self.queues={n:queue.Queue(maxsize=queue_size) for n in self.NAMES}
        self.stats={n:{'submitted':0,'queue_dropped':0,'encoded_frames':0,'repeated_frames':0,'initial_black_frames':0,'resample_skipped':0,'out_of_order':0,'errors':[]} for n in self.NAMES}
        self.threads={};self.writers={};self.files={};self.admission=threading.Lock()
    def start(self):
        if self.started_at is not None:raise RuntimeError('VIDEO_ALREADY_STARTED')
        try:
            for name in self.NAMES:
                path=self.directory/(name+'_video.mp4')
                if path.exists():raise FileExistsError(path)
                w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),self.fps,(640,480))
                self.writers[name]=w
                if not w.isOpened():raise RuntimeError('VIDEO_ENCODER_OPEN_FAILED '+name)
                self.files[name]=(self.directory/(name+'_video_timestamps.csv')).open('x',newline='')
        except BaseException:
            for w in self.writers.values():w.release()
            for f in self.files.values():f.close()
            raise
        self.started_at=self.clock();self.accepting=True
        for name in self.NAMES:
            t=threading.Thread(target=self._encode,args=(name,),name='video-'+name,daemon=True)
            self.threads[name]=t;t.start()
        return self
    def submit(self,name,frame,stamp):
        # No encoder or disk IO on the camera callback/control loop.
        with self.admission:
            if not self.accepting:return
            if name not in self.queues:raise ValueError('UNKNOWN_VIDEO_CAMERA')
            stats=self.stats[name]
            if frame.shape!=(480,640,3) or frame.dtype!=np.uint8 or not math.isfinite(stamp) or stamp>self.clock()+.2:
                stats['errors'].append('INVALID_VIDEO_FRAME');return
            stats['submitted']+=1
            try:self.queues[name].put_nowait((frame.copy(),float(stamp)))
            except queue.Full:stats['queue_dropped']+=1
    def _encode(self,name):
        stats=self.stats[name];writer=self.writers[name];file=self.files[name]
        csvout=csv.writer(file)
        csvout.writerow(['frame_index','video_time_s','host_timeline_time','source_capture_read_complete_time','kind'])
        previous=np.zeros((480,640,3),np.uint8);sample=None;last_seen=None
        def write(frame,stamp,kind):
            i=stats['encoded_frames'];writer.write(frame)
            csvout.writerow([i,i/self.fps,self.started_at+i/self.fps,'' if stamp is None else stamp,kind])
            stats['encoded_frames']+=1
            if kind=='repeat':stats['repeated_frames']+=1
            elif kind=='initial_black':stats['initial_black_frames']+=1
        try:
            while self.accepting or not self.queues[name].empty():
                try:frame,stamp=self.queues[name].get(timeout=.05)
                except queue.Empty:continue
                if last_seen is not None and stamp<last_seen:
                    stats['out_of_order']+=1;continue
                last_seen=stamp
                target=max(0,int((stamp-self.started_at)*self.fps))
                while stats['encoded_frames']<target:write(previous,sample,'repeat' if sample is not None else 'initial_black')
                if stats['encoded_frames']==target:write(frame,stamp,'capture')
                else:stats['resample_skipped']+=1
                previous,sample=frame,stamp
                stats.setdefault('first_capture_time',stamp);stats['last_capture_time']=stamp
            target=max(0,math.ceil((self.ended_at-self.started_at)*self.fps))
            while stats['encoded_frames']<target:write(previous,sample,'repeat' if sample is not None else 'initial_black')
        except Exception as exc:stats['errors'].append(str(exc))
        finally:
            writer.release();file.close()
    def close(self):
        if self.closed:return self.summary()
        with self.admission:
            self.ended_at=self.clock();self.accepting=False
        for n,t in self.threads.items():
            t.join(timeout=5.)
            if t.is_alive():self.stats[n]['errors'].append('VIDEO_CLOSE_TIMEOUT')
        self.closed=True;result=self.summary()
        (self.directory/'video_recording.json').write_text(json.dumps(result,indent=2))
        return result
    def summary(self):
        return {'status':'ERROR' if any(s['errors'] for s in self.stats.values()) else 'CLOSED' if self.closed else 'RECORDING','codec':'mp4v','container':'MP4','width':640,'height':480,'media_fps':self.fps,'started_at_monotonic':self.started_at,'ended_at_monotonic':self.ended_at,'source_timestamp_kind':'host camera read completion; not exposure','timeline':'shared monotonic epoch; repeated/initial-black frames explicitly identified in CSV; media_fps is not actual capture FPS','streams':self.stats}
