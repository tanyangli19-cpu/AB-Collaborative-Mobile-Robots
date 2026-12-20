"""Standalone, supervised return of A/B to calibrated chassis pose. No blind motion."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import time
from pathlib import Path
import cv2
import numpy as np
from vision.camera import open_camera
from vision.aruco_detector import ArucoRobotDetector
from control import robot_client as A, robot_b_client as B
from test_b_full_auto_handoff_v4_4_drop_optimized import detect_shared_markers, parse_status, servo_at

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / 'data' / 'ab_home_poses.json'
WIDTH, HEIGHT = 1280, 720
IDS = {'A': 0, 'B': 2}
NAMES = {0:'A', 2:'B'}
POSITION_TOL = 15.0
ANGLE_TOL = 6.0
EDGE = 100.0
SEPARATION = 220.0  # image-space screening only, not collision avoidance
PWM = 110


def wrap(a):
    return (a + 180) % 360 - 180


def offsets():
    result = {}
    for name, file in [('A','robot_geometry.json'), ('B','robot_b_geometry.json')]:
        d = json.loads((ROOT/'data'/file).read_text(encoding='utf-8'))
        if d['camera_resolution'] != [WIDTH, HEIGHT]:
            raise ValueError('Geometry resolution mismatch: '+name)
        if name == 'B' and d.get('aruco_id') != 2:
            raise ValueError('Wrong B marker calibration')
        v = [float(d[k]) for k in ('marker_forward_offset_px','marker_right_offset_px')]
        if not all(math.isfinite(x) for x in v):
            raise ValueError('Invalid geometry')
        result[name] = v
    return result


def pose(corners, offset):
    p = np.asarray(corners, dtype=float).reshape(4,2)
    f = (p[0]+p[1]-p[2]-p[3])/2
    r = (p[1]+p[2]-p[0]-p[3])/2
    if min(np.linalg.norm(f),np.linalg.norm(r)) < 1e-6:
        raise ValueError('Degenerate marker')
    f /= np.linalg.norm(f); r /= np.linalg.norm(r)
    center = p.mean(axis=0)-offset[0]*f-offset[1]*r
    return np.array([*center,math.degrees(math.atan2(f[1],f[0]))])


def observe(cam, det, geom):
    ok, raw = cam.read()
    if not ok or raw.shape[:2] != (HEIGHT,WIDTH):
        raise RuntimeError('Camera unavailable or resolution changed')
    frame, markers = detect_shared_markers(raw, det)
    poses = {n:pose(markers[i],geom[n]) for n,i in IDS.items() if i in markers}
    return frame, poses


def show(frame, poses, goals=None, message=''):
    for n,p in poses.items():
        xy = tuple(np.rint(p[:2]).astype(int)); cv2.circle(frame,xy,6,(0,255,0),-1)
        cv2.putText(frame,f'{n} {p[2]:.1f} deg',xy,0,.65,(0,255,0),2)
    for n,p in (goals or {}).items():
        xy = tuple(np.rint(p[:2]).astype(int)); cv2.circle(frame,xy,15,(255,255,0),2)
        a=math.radians(p[2]); end=(int(xy[0]+50*math.cos(a)),int(xy[1]+50*math.sin(a)))
        cv2.arrowedLine(frame,xy,end,(255,255,0),2)
    cv2.putText(frame,message,(10,30),0,.65,(0,255,255),2)
    cv2.imshow('AB HOME - Q STOP',frame)
    return cv2.waitKey(1)&255


def checked(fn,*args):
    if fn(*args) is not True:
        raise RuntimeError('Command failed: '+fn.__name__+'; verify physical STOP')


def stop_both():
    failed=[]
    for n,c in [('A',A),('B',B)]:
        try: checked(c.stop)
        except Exception: failed.append(n)
    if failed: raise RuntimeError('STOP UNCONFIRMED: '+','.join(failed)+'; CUT MOTOR POWER')


def prepare_b(confirm_empty=False):
    s=parse_status()
    if not s or s.get('MAGNET') not in ('ON','OFF'):
        raise RuntimeError('B status unknown')
    if s['MAGNET']=='ON':
        if not confirm_empty: raise RuntimeError('Magnet ON: remove/support load before explicit empty confirmation')
        checked(B.magnet_off)
    checked(B.lift_home)
    deadline=time.monotonic()+8
    while time.monotonic()<deadline:
        s=parse_status()
        if servo_at(s,90) and s.get('MAGNET')=='OFF': return
        time.sleep(.2)
    raise RuntimeError('B HOME 90 / MAGNET OFF not confirmed')


def inside(p):
    return EDGE<p[0]<WIDTH-EDGE and EDGE<p[1]<HEIGHT-EDGE


def distance_segment(p,a,b):
    v=b-a; t=np.clip(np.dot(p-a,v)/max(np.dot(v,v),1e-9),0,1)
    return float(np.linalg.norm(p-(a+t*v)))


def stable(samples, count=5):
    if len(samples)<count:return None
    arr=np.array(samples[-count:]); ref=arr[-1,2]
    ang=np.array([wrap(x-ref) for x in arr[:,2]])
    if np.max(np.linalg.norm(arr[:,:2]-np.median(arr[:,:2],axis=0),axis=1))>5 or np.max(np.abs(ang))>4:return None
    return np.array([*np.median(arr[:,:2],axis=0),wrap(ref+np.median(ang))])


def calibrate():
    geom=offsets(); cam=open_camera(1,WIDTH,HEIGHT,30); det=ArucoRobotDetector(NAMES)
    samples={n:[] for n in IDS}
    try:
        while True:
            frame,ps=observe(cam,det,geom)
            for n in IDS:
                samples[n]=(samples[n]+[ps[n]])[-5:] if n in ps else []
            goals={n:stable(samples[n]) for n in IDS}
            ready=all(v is not None for v in goals.values())
            key=show(frame,ps,message='Place both robots at HOME, facing desired direction; F save, Q quit')
            if key in (ord('q'),27):return 2
            if key==ord('f'):
                if not ready or not all(inside(v) for v in goals.values()) or np.linalg.norm(goals['A'][:2]-goals['B'][:2])<SEPARATION:
                    print('HOME NOT SAVED: need stable markers, margins and separation');continue
                HOME.parent.mkdir(exist_ok=True)
                data={'resolution':[WIDTH,HEIGHT],'offsets':geom,'poses':{n:v.tolist() for n,v in goals.items()}}
                tmp=HOME.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(HOME)
                print('HOME SAVED',data['poses']);return 0
    finally:cam.release();cv2.destroyAllWindows()


def load_goals():
    geom=offsets(); data=json.loads(HOME.read_text(encoding='utf-8'))
    if data['resolution'] != [WIDTH,HEIGHT] or data['offsets'] != geom:raise RuntimeError('Recalibrate HOME after geometry change')
    goals={n:np.asarray(data['poses'][n],dtype=float) for n in IDS}
    if any(p.shape!=(3,) or not np.isfinite(p).all() or not inside(p) for p in goals.values()):raise ValueError('Invalid home poses')
    if np.linalg.norm(goals['A'][:2]-goals['B'][:2])<SEPARATION:raise ValueError('Home poses too close')
    return geom,goals


def command(p,goal):
    d=goal[:2]-p[:2]; dist=float(np.linalg.norm(d))
    if dist<=POSITION_TOL:
        err=wrap(goal[2]-p[2])
        if abs(err)<=ANGLE_TOL:return None
    else:
        err=wrap(math.degrees(math.atan2(d[1],d[0]))-p[2])
        direction=1
        if abs(err)>90:
            direction=-1; err=wrap(err+180)
        if abs(err)<=12:
            trim=int(np.clip(round(err*1.5),-12,12))
            return direction*PWM+trim,direction*PWM-trim,150 if dist>100 else 100 if dist>55 else 70 if dist>30 else 30
    sign=1 if err>0 else -1
    return sign*PWM,-sign*PWM,150 if abs(err)>65 else 100 if abs(err)>35 else 70 if abs(err)>20 else 30 if abs(err)>10 else 20


def fast_command(p,goal):
    """Return to a broad home area; avoid chasing small heading errors."""
    d=goal[:2]-p[:2]; dist=float(np.linalg.norm(d))
    if dist<=40.0:
        err=wrap(goal[2]-p[2])
        if abs(err)<=30.0:return None
    else:
        err=wrap(math.degrees(math.atan2(d[1],d[0]))-p[2]); direction=1
        if abs(err)>90:
            direction=-1; err=wrap(err+180)
        if abs(err)<=35.0:
            # Positive trim turns the chassis right in either drive direction.
            # Small trim avoids the large alternating turn/drive corrections.
            trim=int(np.clip(round(err*.30),-6,6))
            return direction*PWM+trim,direction*PWM-trim,150 if dist>75 else 100
    sign=1 if err>0 else -1
    return sign*PWM,-sign*PWM,150 if abs(err)>65 else 100 if abs(err)>45 else 70


def corridor_clear(p,g,o):
    # Conservative entire direct corridor plus a 40px pulse/pose buffer.
    return inside(p) and inside(o) and distance_segment(o[:2],p[:2],g[:2])>=SEPARATION+40


def corridors_clear(p,g,o,h):
    # Sample both full direct corridors (including crossing paths).
    return all(distance_segment(p[:2]+t*(g[:2]-p[:2]),o[:2],h[:2])>=SEPARATION+40
               for t in np.linspace(0,1,101)) and all(distance_segment(o[:2]+t*(h[:2]-o[:2]),p[:2],g[:2])>=SEPARATION+40
               for t in np.linspace(0,1,101))


def return_home(order=('B','A'),confirm_empty=False,parallel=True,profile='careful'):
    if profile not in ('careful','fast'):raise ValueError('Unknown home profile')
    fast=profile=='fast'
    decide=fast_command if fast else command
    sample_count=2 if fast else 5
    cooldown=.15 if fast else .25
    arrival_count=2 if fast else 3
    geom,goals=load_goals(); clients={'A':A,'B':B}
    for c in clients.values():
        if not callable(getattr(c,'pulse',None)):raise RuntimeError('Local pulse firmware/client required')
    cam=None
    try:
        stop_both()
        if 'B' in order:prepare_b(confirm_empty)
        else:
            s=parse_status()
            if not servo_at(s,90) or s.get('MAGNET')!='OFF':raise RuntimeError('A-only return requires B already HOME 90 / OFF')
        cam=open_camera(1,WIDTH,HEIGHT,30);det=ArucoRobotDetector(NAMES)
        start=time.monotonic(); counts={n:0 for n in IDS}; samples={n:[] for n in IDS}; arrived={n:0 for n in IDS}; done=set(); last=0.; missing=None; blocked=None
        print('HOME V4 | MODE:',profile.upper(),'| PARALLEL:',parallel,'| REVERSE ENABLED | MAX PULSE 150ms',flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            while not all(n in done for n in order):
                now=time.monotonic()
                if now-start>180:raise RuntimeError('HOME overall timeout')
                frame,ps=observe(cam,det,geom)
                if show(frame,ps,goals,f'HOME {profile.upper()} | A {counts["A"]} B {counts["B"]} | Q STOP') in (ord('q'),27):raise KeyboardInterrupt('Home aborted')
                if len(ps)!=2:
                    if missing is None:stop_both();missing=now
                    samples={n:[] for n in IDS};arrived={n:0 for n in IDS}
                    if now-missing>5:raise RuntimeError('A/B marker missing')
                    continue
                missing=None
                if now-last<cooldown:continue
                for n in IDS:samples[n]=(samples[n]+[ps[n]])[-sample_count:]
                poses={n:stable(samples[n],sample_count) for n in IDS}
                if any(v is None for v in poses.values()):continue
                if any(not inside(v) for v in poses.values()):raise RuntimeError('HOME EDGE - reposition manually')
                for n in done:
                    if decide(poses[n],goals[n]) is not None:raise RuntimeError(n+' moved after HOME DONE')
                pending=[n for n in order if n not in done]; cmds={}
                for n in pending:
                    cmd=decide(poses[n],goals[n])
                    if cmd is None:
                        arrived[n]+=1
                        if arrived[n]>=arrival_count:checked(clients[n].stop);done.add(n);print(n,'HOME DONE',poses[n].tolist(),flush=True)
                    else:
                        arrived[n]=0
                        if counts[n]>=100:raise RuntimeError(n+' home pulse limit')
                        other='B' if n=='A' else 'A'
                        if corridor_clear(poses[n],goals[n],poses[other]):cmds[n]=cmd
                if len(cmds)==2 and (not parallel or not corridors_clear(poses['A'],goals['A'],poses['B'],goals['B'])):
                    cmds={n:cmds[n] for n in order if n in cmds and n==next(k for k in order if k in cmds)}
                if not parallel and pending and pending[0] not in done:
                    cmds={n:v for n,v in cmds.items() if n==pending[0]}
                if not cmds:
                    if all(n in done for n in order):break
                    if any(decide(poses[n],goals[n]) is None for n in pending):blocked=None;continue
                    if blocked is None:blocked=now;print('HOME PATH BLOCKED - waiting safely',flush=True)
                    if now-blocked>5:raise RuntimeError('HOME corridors blocked; reposition manually')
                    continue
                blocked=None
                if 'B' in cmds:
                    s=parse_status()
                    if fast and not s:
                        stop_both()
                        print('FAST HOME STATUS UNKNOWN - STOP; retry read only',flush=True)
                        for _ in range(2):
                            time.sleep(.25)
                            s=parse_status()
                            if s:break
                        if not s:raise RuntimeError('B home status unavailable after retries')
                        if not servo_at(s,90) or s.get('MAGNET')!='OFF':raise RuntimeError('B home interlock changed')
                        samples={n:[] for n in IDS};arrived={n:0 for n in IDS};last=time.monotonic()
                        continue
                    if not servo_at(s,90) or s.get('MAGNET')!='OFF':raise RuntimeError('B home interlock changed')
                # No more motion until both local pulse ACKs have arrived.
                futures={n:pool.submit(checked,clients[n].pulse,*cmd) for n,cmd in cmds.items()}
                for n,f in futures.items():f.result();counts[n]+=1
                print('HOME PULSE',cmds,flush=True)
                last=time.monotonic();samples={n:[] for n in IDS}
        print('AB RETURN COMPLETE');return 0
    except BaseException:
        try:checked(B.lift_stop)
        except Exception:print('B LIFT STOP UNCONFIRMED; inspect hardware')
        raise
    finally:
        try:stop_both()
        finally:
            if cam is not None:cam.release()
            cv2.destroyAllWindows()


def main():
    p=argparse.ArgumentParser();p.add_argument('--calibrate',action='store_true');p.add_argument('--robot',choices=['A','B','both'],default='both');p.add_argument('--order',choices=['BA','AB'],default='BA');p.add_argument('--confirm-empty',action='store_true',help='Operator physically confirmed no suspended load');p.add_argument('--sequential',action='store_true');p.add_argument('--profile',choices=('careful','fast'),default='careful');args=p.parse_args()
    if args.calibrate:return calibrate()
    return return_home(tuple(args.order) if args.robot=='both' else (args.robot,),args.confirm_empty,parallel=not args.sequential,profile=args.profile)

if __name__=='__main__':
    raise SystemExit(main())
