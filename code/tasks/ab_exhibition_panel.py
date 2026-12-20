"""Desktop exhibition panel; existing A/B/home controllers remain unchanged."""
from __future__ import annotations
import argparse
import os
import sys
import subprocess
import time
import uuid
import json
import queue
import threading
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / 'data' / 'ab_exhibition_trials'
MODULE = 'tasks.ab_exhibition_panel'


def cancelled():
    path = os.environ.get('AB_EXHIBITION_CANCEL')
    return bool(path and Path(path).exists())


def check_cancel():
    if cancelled():
        raise KeyboardInterrupt('Panel STOP requested')


def install_cancel_key():
    import cv2
    original = cv2.waitKey
    def key(delay):
        check_cancel()
        return original(delay)
    cv2.waitKey = key


def can_recover_a(code, events):
    names = {e.get('event') for e in events}
    faults = [e.get('reason') for e in events if e.get('event') == 'A_FAULT']
    retreat = [e for e in events if e.get('event') == 'A_RETREAT_VISION_TIMEOUT_STOPPED']
    return (code == 2 and 'A_RETREAT_START' in names and 'A_PUSH_START' in names
            and 'A_DONE' not in names and len(retreat) == 1
            and bool(faults) and all(r == 'CONTROLLER/RETREAT FAULT - MANUAL INSPECTION' for r in faults))


def stage(name, path):
    from tasks import ab_stage_runner_home as runner
    from tasks import ab_stage_runner as original
    check_cancel()
    if name == 'B':
        return runner.run_b(path)
    from tasks import auto_push_circle_stage3129 as a
    hold = a.VisualRetreat.hold
    def observed_hold(self, why):
        hold(self, why)
        if why == 'ARUCO TIMEOUT - INSPECT' and self.state == 'HOLD':
            original.write_event(path, 'A_RETREAT_VISION_TIMEOUT_STOPPED',
                                 pulses=self.pulses, reason=why)
    a.VisualRetreat.hold = observed_hold
    try:
        return original.run_a(path)
    finally:
        a.VisualRetreat.hold = hold


def handoff(path, timeout=30.0, clearance=100.0):
    # Same circular W and existing B clearance checks, with stationary A/B checks.
    import cv2
    import numpy as np
    import math
    from vision.camera import open_camera
    from vision.block_detector import BlockDetector
    from vision.aruco_detector import ArucoRobotDetector
    from control.push_planner import w_zone
    from test_b_pickup_geometry import detect_red_groups, ROBOT_NAMES
    from test_b_full_auto_handoff_v4_4_drop_optimized import (
        load_auto_config, a_near_handoff, detect_shared_markers, candidate_in_handoff)
    from tasks.ab_sequential_home import event
    cfg = load_auto_config()
    zone = w_zone(1280,720); cx,cy,r = zone
    cam = open_camera(1,1280,720,30)
    detector = BlockDetector(); aruco = ArucoRobotDetector(ROBOT_NAMES)
    start = time.monotonic(); anchor = None; since = None; count = 0; last = ''
    win = 'AB handoff verification - Q stops'
    try:
        while time.monotonic()-start < timeout:
            check_cancel()
            ok,raw = cam.read()
            if not ok or raw.shape[:2] != (720,1280):
                raise RuntimeError('Handoff camera unavailable or resolution changed')
            frame,markers = detect_shared_markers(raw,aruco)
            _,_,mask = detector.detect(raw.copy())
            point = candidate_in_handoff(detect_red_groups(mask),zone)
            ac,bc = markers.get(0),markers.get(2)
            a = None if ac is None else np.asarray(ac,dtype=float).reshape(4,2)
            b = None if bc is None else np.asarray(bc,dtype=float).reshape(4,2)
            ax = None if a is None else a.mean(axis=0)
            bx = None if b is None else b.mean(axis=0)
            distance = -math.inf if ax is None else math.dist(ax,(cx,cy))-r
            safe = (ax is not None and bx is not None and point is not None
                    and distance >= clearance and not a_near_handoff(ax,point,zone,cfg['a_robot_clearance_px']))
            now = time.monotonic()
            if safe:
                snapshot = (a,b,np.asarray(point,dtype=float))
                if anchor is None or any(float(np.max(np.linalg.norm(v-u,axis=-1)))>8 for v,u in zip(snapshot,anchor)):
                    anchor = tuple(v.copy() for v in snapshot); since = now; count = 1
                else:
                    count += 1
                reason = 'W + both robots clear; checking stationary pose'
                if count >= 5 and now-since >= .8:
                    event(path,'HANDOFF_READY',a_xy=ax.tolist(),b_xy=bx.tolist(),block_xy=point.tolist(),w_center=[cx,cy],w_radius=r,block_center_error_px=math.dist(point,(cx,cy)),a_distance_from_w_edge_px=distance)
                    return
            else:
                anchor=None; since=None; count=0
                reason = ('Waiting for both ArUco markers' if ax is None or bx is None else
                          'Need exactly one red block fully inside W' if point is None else 'A not clear of W / pickup')
            if reason != last: print('[HANDOFF]',reason,flush=True); last=reason
            cv2.circle(frame,(int(cx),int(cy)),int(r),(0,200,0),2)
            cv2.putText(frame,reason,(15,30),0,.6,(0,255,255),2)
            cv2.imshow(win,frame)
            if cv2.waitKey(1)&255 in (ord('q'),27): raise KeyboardInterrupt('Handoff cancelled')
        raise RuntimeError('Handoff verification timeout: '+last)
    finally:
        cam.release(); cv2.destroyAllWindows()


def child(*args):
    check_cancel()
    result = subprocess.run([sys.executable,'-u','-m',MODULE,*map(str,args)],cwd=str(ROOT),check=False)
    check_cancel()
    return result.returncode


def cycle(path,home_profile="careful",parallel=False):
    from tasks import ab_sequential_home as old
    from tasks.ab_return_home import load_goals, stop_both, prepare_b
    path.parent.mkdir(parents=True,exist_ok=True)
    current='PRECHECK'; result='FAILED'; delivered=False; recovered=False
    old.event(path,'EXHIBITION_START',home_profile=home_profile,strategy='SIMULTANEOUS' if parallel else 'SEQUENTIAL')
    try:
        old.validate_sources(); load_goals(); check_cancel(); stop_both(); prepare_b(False)
        current='A'; print('PANEL STAGE: A',flush=True)
        code=child('--worker','PARALLEL_A' if parallel else 'A','--events',path)
        events=old.load_events(path)
        if code != 0 or not old.first(events,'A_DONE'):
            if parallel or not can_recover_a(code,events): raise RuntimeError('A incomplete; not an eligible retreat recovery')
            recovered=True
            old.event(path,'A_RETREAT_RECOVERY_PENDING')
        current='HANDOFF'; print('PANEL STAGE: HANDOFF',flush=True)
        stop_both(); check_cancel(); handoff(path)
        if recovered: old.event(path,'A_HANDOFF_RECOVERED',verified_retreat=False)
        current='B'; print('PANEL STAGE: B',flush=True)
        if child('--worker','B','--events',path)!=0 or not old.first(old.load_events(path),'B_PHASE','DONE'):
            raise RuntimeError('B delivery incomplete')
        delivered=True; old.event(path,'EXHIBITION_DELIVERY_DONE')
        current='HOME'; print('PANEL STAGE: HOME',flush=True)
        old.event(path,'HOME_START',profile=home_profile)
        if child('--worker','HOME','--home-profile',home_profile)!=0: raise RuntimeError('Return home incomplete')
        old.event(path,'HOME_DONE'); result='DONE'
    except (Exception,KeyboardInterrupt) as exc:
        result='STOPPED' if cancelled() or isinstance(exc,KeyboardInterrupt) else 'FAILED'
        old.event(path,'EXHIBITION_ABORT',stage=current,reason=str(exc)); print('PANEL ERROR:',exc,flush=True)
    finally:
        try: stop_both()
        except Exception as exc:
            result='FAILED'; old.event(path,'STOP_UNCONFIRMED',reason=str(exc)); print('CUT MOTOR POWER:',exc,flush=True)
        old.event(path,'EXHIBITION_RESULT',status=result,delivery_controller_done=delivered,retreat_recovered=recovered)
        print('PANEL RESULT:',result,flush=True)
    return 0 if result=='DONE' else 2


def worker(args):
    install_cancel_key(); check_cancel()
    if args.worker in ('CYCLE','PARALLEL'): return cycle(args.events,args.home_profile,args.worker=='PARALLEL')
    from tasks.ab_return_home import stop_both
    try:
        if args.worker=='PARALLEL_A':
            from tasks.ab_exhibition_parallel import run_a
            return run_a(args.events,check_cancel)
        if args.worker in ('A','B'):
            if args.standalone: stop_both()
            if args.worker=='A' and args.standalone:
                from test_b_full_auto_handoff_v4_4_drop_optimized import parse_status, servo_at
                status=parse_status()
                if not status or not servo_at(status,90) or status.get('MAGNET')!='OFF':
                    raise RuntimeError('A-only requires B HOME 90 / MAGNET OFF')
            if args.worker=='B' and args.standalone:
                from tasks.ab_return_home import prepare_b
                prepare_b(False)
                # Verify W and both stationary robots before independent pickup.
                handoff(args.events)
            return stage(args.worker,args.events)
        from tasks import ab_return_home as home
        if args.worker=='CALIBRATE': return home.calibrate()
        return home.return_home(confirm_empty=args.confirm_empty,profile=args.home_profile)
    finally:
        stop_both()


def gui():
    import tkinter as tk
    from tkinter import ttk, messagebox
    root=tk.Tk(); root.title('AB Robot Exhibition'); root.geometry('1040x780'); root.minsize(900,700)
    root.columnconfigure(0,weight=1); root.rowconfigure(4,weight=1)
    status=tk.StringVar(value='READY'); stats=tk.StringVar(value=''); proc=None; cancel_path=None; pending_close=False; mode=None
    messages=queue.Queue(); started=0.; stop_requested=False
    auto_home=tk.StringVar(value='careful')
    ttk.Label(root,text='AB ROBOT CONTROL',font=('Segoe UI',23,'bold')).grid(row=0,column=0,sticky='w',padx=22,pady=(20,4))
    ttk.Label(root,textvariable=status,font=('Segoe UI',15)).grid(row=1,column=0,sticky='w',padx=22,pady=5)
    bar=ttk.Frame(root); bar.grid(row=2,column=0,sticky='ew',padx=22,pady=10)
    for col in range(3): bar.columnconfigure(col,weight=1,uniform='controls')
    ttk.Label(root,textvariable=stats).grid(row=3,column=0,sticky='w',padx=22,pady=4)
    log=tk.Text(root,wrap='word',height=15,font=('Consolas',10),state='disabled'); log.grid(row=4,column=0,sticky='nsew',padx=22,pady=(0,12))
    ttk.Label(root,text='Keep table clear. STOP is cooperative; use physical motor cutoff if motion persists.').grid(row=5,column=0,sticky='w',padx=22,pady=(0,16))
    def append(s):
        log.configure(state='normal'); log.insert('end',s+'\n'); log.see('end'); log.configure(state='disabled')
    def refresh():
        counts={'SEQUENTIAL':[0,0,0],'SIMULTANEOUS':[0,0,0]}
        for file in LOG.glob('*.jsonl'):
            try:
                ev=[json.loads(x) for x in file.read_text(encoding='utf-8').splitlines() if x.strip()]
                start=next((e for e in ev if e.get('event')=='EXHIBITION_START'),None)
                if start is None:continue
                c=counts[start.get('strategy','SEQUENTIAL')]
                c[0]+=1
                c[1]+=int(any(e.get('event')=='EXHIBITION_DELIVERY_DONE' for e in ev))
                c[2]+=int(any(e.get('event')=='EXHIBITION_RESULT' and e.get('status')=='DONE' for e in ev))
            except (OSError,ValueError): pass
        stats.set(' | '.join(f'{k}: {v[0]} trials / {v[1]} delivery / {v[2]} full' for k,v in counts.items()))
    def launch(kind,home_profile=None):
        nonlocal proc,cancel_path,mode,started,stop_requested
        if proc is not None: return
        profile=home_profile or auto_home.get()
        confirm=False
        if kind=='HOME' or (kind in ('CYCLE','PARALLEL') and profile=='fast'):
            confirm=messagebox.askyesno('Return home / '+profile.upper(),'Confirm no suspended block, and both return paths are clear. Continue?')
            if not confirm:return
        if kind=='PARALLEL':
            if not messagebox.askyesno('Supervised parallel trial','Confirm both robots powered, empty magnet, clear left-side B corridor and A push/retreat path. Keep physical cutoff ready. Continue?'):return
        if kind in ('A','B'):
            prompt = ('Place one red block outside W; keep B stationary and A path clear.' if kind=='A' else 'Place one red block fully inside W; A must be visible, stationary and clear of pickup. Verify magnet empty and box ready.')
            if not messagebox.askyesno('Standalone '+kind,prompt+' Continue?'):return
        LOG.mkdir(parents=True,exist_ok=True)
        uid=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
        cancel_path=LOG/(uid+'.cancel'); env=os.environ.copy();env['AB_EXHIBITION_CANCEL']=str(cancel_path);env['PYTHONIOENCODING']='utf-8'
        cmd=[sys.executable,'-u','-m',MODULE,'--worker',kind,'--home-profile',profile]
        if kind in ('CYCLE','PARALLEL','A','B'):
            event_dir=LOG if kind in ('CYCLE','PARALLEL') else LOG/'debug'
            event_dir.mkdir(parents=True,exist_ok=True)
            cmd+=['--events',str(event_dir/(uid+'.jsonl'))]
        if kind in ('A','B'):cmd+=['--standalone']
        if confirm and kind=='HOME':cmd+=['--confirm-empty']
        try: proc=subprocess.Popen(cmd,cwd=str(ROOT),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',stdin=subprocess.DEVNULL)
        except OSError as exc: messagebox.showerror('Launch failed',str(exc));return
        mode=kind;started=time.monotonic();stop_requested=False;status.set('RUNNING '+kind)
        for b in buttons:b.configure(state='disabled')
        home_choice.configure(state='disabled')
        stop.configure(state='normal');append('=== '+kind+' | HOME '+profile.upper()+' ===')
        local=proc
        def reader():
            for line in local.stdout:messages.put(('line',line.rstrip()))
            messages.put(('exit',local.wait()))
        threading.Thread(target=reader,daemon=True).start()
    def request_stop():
        nonlocal stop_requested
        if proc is None:return
        stop_requested=True;cancel_path.touch();status.set('STOP REQUESTED - verify physical stop');stop.configure(state='disabled')
    def close():
        nonlocal pending_close
        if proc is None:root.destroy();return
        pending_close=True;request_stop()
    def poll():
        nonlocal proc,cancel_path
        try:
            while True:
                typ,value=messages.get_nowait()
                if typ=='line':
                    append(value)
                    if value.startswith('PANEL STAGE:') and not stop_requested:status.set(value.replace('PANEL STAGE:','RUNNING'))
                else:
                    proc=None
                    if cancel_path:cancel_path.unlink(missing_ok=True)
                    status.set(('STOPPED - inspect both robots' if stop_requested else 'COMPLETE' if value==0 else 'FAILED - inspect log')+f' | {time.monotonic()-started:.1f}s')
                    for b in buttons:b.configure(state='normal')
                    home_choice.configure(state='readonly')
                    stop.configure(state='disabled');refresh()
                    if pending_close:root.destroy();return
        except queue.Empty:pass
        root.after(100,poll)
    buttons=[]
    primary=tk.Button(bar,text='START AB SEQUENTIAL',command=lambda:launch('CYCLE'),
                      bg='#1769D2',fg='white',activebackground='#1056B3',activeforeground='white',
                      disabledforeground='#DCE8F8',font=('Segoe UI',16,'bold'),relief='flat',cursor='hand2',pady=12)
    primary.grid(row=0,column=0,columnspan=3,sticky='ew',pady=(0,4));buttons.append(primary)
    parallel=tk.Button(bar,text='START AB SIMULTANEOUS',command=lambda:launch('PARALLEL'),bg='#1769D2',fg='white',activebackground='#1056B3',activeforeground='white',disabledforeground='#DCE8F8',font=('Segoe UI',16,'bold'),relief='flat',cursor='hand2',pady=8)
    parallel.grid(row=2,column=0,columnspan=3,sticky='ew',pady=(0,4));buttons.append(parallel)
    ttk.Label(bar,text='A pushes while B approaches the waiting point; B picks only after A clears W.',anchor='center').grid(row=3,column=0,columnspan=3,sticky='ew',pady=(0,8))
    ttk.Label(bar,text='Full cycle: A pushes into W, B picks up and deposits, then both return home.',
              anchor='center').grid(row=1,column=0,columnspan=3,sticky='ew',pady=(0,12))
    def control(label,kind,profile,description,row,col):
        cell=ttk.Frame(bar);cell.grid(row=row,column=col,sticky='nsew',padx=4,pady=(0,9))
        button=ttk.Button(cell,text=label,command=lambda:launch(kind,profile))
        button.pack(fill='x',ipady=5);buttons.append(button)
        ttk.Label(cell,text=description,wraplength=265,justify='left').pack(anchor='w',pady=(3,0))
    control('START A ONLY','A',None,'Push the block into W and retreat. No B task or return.',4,0)
    control('START B ONLY','B',None,'Pick up from W and deposit in the box. No return.',4,1)
    control('CALIBRATE HOME','CALIBRATE',None,'Save both robots’ initial positions and headings.',4,2)
    control('CAREFUL HOME','HOME','careful','Return both robots with tighter pose tolerances.',5,0)
    control('FAST HOME','HOME','fast','Return both robots quickly with wider tolerances.',5,1)
    cell=ttk.Frame(bar);cell.grid(row=5,column=2,sticky='nsew',padx=4,pady=(0,9))
    stop=ttk.Button(cell,text='STOP',command=request_stop,state='disabled');stop.pack(fill='x',ipady=5)
    ttk.Label(cell,text='Request a safe stop of the active task.',wraplength=265).pack(anchor='w',pady=(3,0))
    options=ttk.Frame(bar);options.grid(row=6,column=0,columnspan=3,sticky='ew',pady=(2,0))
    ttk.Label(options,text='Automatic return after START AB:').pack(side='left',padx=(0,8))
    home_choice=ttk.Combobox(options,textvariable=auto_home,values=('careful','fast'),state='readonly',width=12)
    home_choice.pack(side='left')
    ttk.Button(options,text='EXIT',command=close).pack(side='right',padx=(8,0))
    ttk.Label(options,text='Close panel (stop active task first).').pack(side='right')
    root.bind('<Escape>',lambda event: request_stop() if proc is not None else close())
    root.protocol('WM_DELETE_WINDOW',close);refresh();root.after(100,poll);root.mainloop()


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',choices=('CYCLE','PARALLEL','PARALLEL_A','A','B','HOME','CALIBRATE'));p.add_argument('--events',type=Path);p.add_argument('--standalone',action='store_true');p.add_argument('--confirm-empty',action='store_true');p.add_argument('--home-profile',choices=('careful','fast'),default='careful');a=p.parse_args()
    if not a.worker:gui();return 0
    if a.worker in ('CYCLE','PARALLEL','PARALLEL_A','A','B') and a.events is None:p.error('--events required')
    try:return worker(a)
    except (Exception,KeyboardInterrupt) as exc:print('WORKER STOP/ERROR:',exc,flush=True);return 2

if __name__=='__main__':raise SystemExit(main())
