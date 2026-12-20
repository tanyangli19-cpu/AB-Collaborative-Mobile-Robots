"""AB S1 exhibition: one-block handoff and independent return home.

No edits to either tested controller. Run from the project root:
    python -m tasks.ab_sequential_home --trial-id HOME_01

A and B run in SEPARATE processes and own the same camera at different times.
The coordinator owns the camera ONLY between stages. S2 will require a shared
continuous camera pipeline; this implementation deliberately tests S1 first.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
DEFAULT_LOG_DIR = DATA / 'ab_home_trials'
FIELDS = [
    'trial_id', 'strategy', 'utc_started', 'status', 'failure_stage', 'failure_reason',
    'manual_interventions', 'physical_success', 'notes',
    'w_center_x_px', 'w_center_y_px', 'w_radius_px',
    'handoff_clearance_px', 'b_a_clearance_px',
    'a_start_x_px', 'a_start_y_px', 'b_start_x_px', 'b_start_y_px',
    'block_w_x_px', 'block_w_y_px', 'block_center_error_px',
    'a_reverse_pulses', 'a_reverse_progress_px',
    'a_scan_plan_s', 'a_navigation_s', 'a_push_s', 'a_retreat_s', 'a_total_s',
    'handoff_gate_s', 'b_startup_and_stability_s', 'handoff_delay_s',
    'b_approach_s', 'b_magnet_s', 'b_pickup_s', 'b_transport_s', 'b_drop_s', 'b_total_s', 'total_s',
    'vision_fault_count', 'communication_fault_count', 'all_faults',
    'delivery_status', 'home_status', 'home_s', 'cycle_total_s',
]


def event(path, name, **details):
    record = {'event': name, 't': time.monotonic(),
              'utc': datetime.now(timezone.utc).isoformat(), **details}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
    print('[AB]', name, details, flush=True)


def load_events(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def first(events, name, phase=None):
    return next((e for e in events if e['event'] == name and
                 (phase is None or e.get('phase') == phase)), None)


def delta(later, earlier):
    return round(later['t'] - earlier['t'], 3) if later and earlier else ''


def validate_sources():
    required = [
        ROOT / 'tasks' / 'auto_push_circle_stage3129.py',
        ROOT / 'tasks' / 'ab_stage_runner.py',
        ROOT / 'tasks' / 'ab_stage_runner_home.py',
        ROOT / 'test_b_full_auto_handoff_v4_4_drop_optimized.py',
        ROOT / 'test_b_pickup_geometry.py',
        ROOT / 'control' / 'robot_b_client.py',
        DATA / 'zones_circle.json',
        DATA / 'robot_b_auto_v4_config.json',
        DATA / 'robot_b_geometry.json',
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError('Missing project files:\n  ' + '\n  '.join(missing))


def run_stage(stage, events_path):
    cmd = [sys.executable, '-m', 'tasks.ab_stage_runner_home', stage,
           '--events', str(events_path)]
    print('\n=== START ROBOT', stage, '===', flush=True)
    # No shell, one stage at a time. Camera closes in each stage finally block.
    result = subprocess.run(cmd, cwd=str(ROOT), check=False)
    print('=== ROBOT', stage, 'EXIT', result.returncode, '===', flush=True)
    return result.returncode


def gate(events_path, timeout_s, a_clearance_px, show_window=True):
    """Observe stationary handoff after A has exited. Does not command motion."""
    import cv2
    import numpy as np
    from vision.camera import open_camera
    from vision.block_detector import BlockDetector
    from control.push_planner import w_zone
    from tasks.auto_push_circle_stage3129 import groups_from_mask
    from test_b_pickup_geometry import detect_red_groups, ROBOT_NAMES
    from vision.aruco_detector import ArucoRobotDetector
    from test_b_full_auto_handoff_v4_4_drop_optimized import (
        load_auto_config, a_near_handoff, detect_shared_markers, candidate_in_handoff,
    )

    b_config = load_auto_config()
    cam = open_camera(1, 1280, 720, 30)  # B V4.4 uses camera ID 1, 1280x720
    detector = BlockDetector()
    aruco = ArucoRobotDetector(ROBOT_NAMES)
    stable_count = 0
    previous_block = None
    start = time.monotonic()
    last_reason = ''
    try:
        while time.monotonic() - start < timeout_s:
            ok, raw = cam.read()
            if not ok:
                raise RuntimeError('CAMERA FAILURE DURING HANDOFF GATE')
            h, w = raw.shape[:2]
            if (w,h) != (1280,720):
                raise RuntimeError("Handoff camera resolution changed")
            zone = w_zone(w, h)
            cx, cy, radius = zone
            _, _, mask = detector.detect(raw.copy())
            groups_a = groups_from_mask(mask, zone)
            groups_b = detect_red_groups(mask)
            _, markers = detect_shared_markers(raw, aruco)
            a_corners = markers.get(0)
            b_corners = markers.get(2)
            a_xy = (np.mean(np.asarray(a_corners).reshape(-1, 2), axis=0)
                    if a_corners is not None else None)
            b_xy = (np.mean(np.asarray(b_corners).reshape(-1, 2), axis=0)
                    if b_corners is not None else None)
            inside_groups = [g for g in groups_a if g['inside']]
            block = inside_groups[0] if len(inside_groups) == 1 else None
            point = candidate_in_handoff(groups_b, zone)
            if block is None or not block['inside']:
                point = None
            distance = (math.dist(a_xy, (cx, cy)) - radius
                        if a_xy is not None else float('-inf'))
            # Important: marker-centre clearance alone is not a chassis/plate
            # collision guarantee. Also apply B's existing H/160px exclusion.
            safe = (a_xy is not None and b_xy is not None and point is not None
                    and block['inside'] and distance >= a_clearance_px
                    and not a_near_handoff(a_xy, point, zone,
                                           b_config['a_robot_clearance_px']))
            if safe:
                # Only a short W/pose confirmation here. B's ORIGINAL
                # candidate detector performs the authoritative 2s/12-frame
                # stationary-block check once B launches. Do not wait twice.
                if previous_block is not None and np.linalg.norm(point - previous_block) <= 8.0:
                    stable_count += 1
                else:
                    stable_count = 1
                previous_block = point.copy()
                if stable_count >= 3:
                    x, y = [round(float(v), 2) for v in point]
                    details = dict(a_xy=[round(float(v), 2) for v in a_xy],
                                   b_xy=[round(float(v), 2) for v in b_xy],
                                   block_xy=[x, y], w_center=[cx, cy],
                                   w_radius=radius,
                                   block_center_error_px=round(math.dist((x, y), (cx, cy)), 2),
                                   a_distance_from_w_edge_px=round(distance, 2))
                    event(events_path, 'HANDOFF_READY', **details)
                    return details
                reason = 'W/POSE VALIDATION 3 FRAMES; B WILL VERIFY BLOCK STABILITY'
            else:
                stable_count = 0
                previous_block = None
                if a_xy is None:
                    reason = 'A ARUCO ID 0 NOT VISIBLE - NO HANDOFF'
                elif b_xy is None:
                    reason = 'B ARUCO ID 2 NOT VISIBLE - NO HANDOFF'
                elif block is None or not block['inside']:
                    reason = 'NEED EXACTLY ONE RED BLOCK FULLY INSIDE W'
                elif distance < a_clearance_px:
                    reason = f'A TOO CLOSE TO W: {distance:.1f} < {a_clearance_px:.1f}px'
                else:
                    reason = 'A TOO CLOSE TO B HANDOFF ROI/BLOCK (B SAFETY GATE)'
            if reason != last_reason:
                print('[AB GATE]', reason, flush=True)
                last_reason = reason
            if show_window:
                frame = raw.copy()
                cv2.circle(frame, (int(cx), int(cy)), int(radius), (0, 200, 0), 2)
                cv2.circle(frame, (int(cx), int(cy)), int(radius + a_clearance_px),
                           (0, 165, 255), 1)
                cv2.putText(frame, reason[:90], (12, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
                cv2.putText(frame, 'Q = ABORT (NO B START)', (12, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
                cv2.imshow('AB S1 - HANDOFF GATE', frame)
                if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                    raise RuntimeError('USER ABORTED HANDOFF GATE')
        raise TimeoutError(f'HANDOFF GATE TIMEOUT: {last_reason}')
    finally:
        cam.release()
        if show_window:
            cv2.destroyWindow('AB S1 - HANDOFF GATE')


def summarize(events, row):
    a_start = first(events, 'A_MISSION_START')
    a_work = first(events, 'A_WORK_START')
    a_push = first(events, 'A_PUSH_START')
    a_retreat = first(events, 'A_RETREAT_START')
    a_done = first(events, 'A_DONE')
    ready = first(events, 'HANDOFF_READY')
    b_process = first(events, 'B_PROCESS_START')
    b_start = first(events, 'B_PHASE', 'HOMING') or first(events, 'B_PHASE', 'APPROACH')
    b_lower = first(events, 'B_PHASE', 'LOWERING')
    b_pick = first(events, 'B_PHASE', 'TURN_TO_D') or first(events, 'B_PHASE', 'TURN_RIGHT')
    b_drop = first(events, 'B_PHASE', 'DROP_LOWER')
    b_done = first(events, 'B_PHASE', 'DONE')
    row.update({
        'a_scan_plan_s': delta(a_work, a_start),
        'a_navigation_s': delta(a_push, a_work),
        'a_push_s': delta(a_retreat, a_push),
        'a_retreat_s': delta(a_done, a_retreat),
        'a_total_s': delta(a_done, a_start),
        'handoff_gate_s': delta(ready, a_done),
        'b_startup_and_stability_s': delta(b_start, b_process),
        'handoff_delay_s': delta(b_start, a_done),
        'b_approach_s': delta(b_lower, b_start),
        'b_magnet_s': delta(b_pick, b_lower),
        'b_pickup_s': delta(b_pick, b_start),
        'b_transport_s': delta(b_drop, b_pick),
        'b_drop_s': delta(b_done, b_drop),
        'b_total_s': delta(b_done, b_start),
        'total_s': delta(b_done, a_start),
    })
    if a_work and a_work.get('a_start_xy'):
        row['a_start_x_px'], row['a_start_y_px'] = a_work['a_start_xy']
    if a_done:
        row['a_reverse_pulses'] = a_done.get('reverse_pulses', '')
        row['a_reverse_progress_px'] = a_done.get('reverse_progress_px', '')
    if ready:
        row['w_center_x_px'], row['w_center_y_px'] = ready['w_center']
        row['w_radius_px'] = ready['w_radius']
        row['b_start_x_px'], row['b_start_y_px'] = ready['b_xy']
        row['block_w_x_px'], row['block_w_y_px'] = ready['block_xy']
        row['block_center_error_px'] = ready['block_center_error_px']
    faults = [e for e in events if e['event'] in ('A_FAULT', 'B_FAULT')]
    messages = [str(e.get('reason', '')) for e in faults]
    row['all_faults'] = ' | '.join(messages)
    row['vision_fault_count'] = sum(any(s in m.upper() for s in
        ('CAMERA', 'ARUCO', 'VISION', 'TARGET LOST', 'RED MISSING')) for m in messages)
    row['communication_fault_count'] = sum(any(s in m.upper() for s in
        ('NETWORK', 'COMM', 'COMMAND FAILED', 'STATUS LOST', 'STOP FAILED')) for m in messages)


def append_csv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open('a', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, '') for field in FIELDS})


def main():
    p = argparse.ArgumentParser(description='AB S1 one-block handoff + return home')
    p.add_argument('--home-order', choices=('BA','AB'), default='BA')
    p.add_argument('--trial-id', required=True)
    p.add_argument('--a-clearance-px', type=float, default=100.0,
                   help='ADDITIONAL marker-center clearance beyond W edge; calibrate physically')
    p.add_argument('--gate-timeout', type=float, default=30.0)
    p.add_argument('--non-interactive', action='store_true')
    p.add_argument('--no-gate-window', action='store_true')
    args = p.parse_args()
    if not args.trial_id or not all(c.isalnum() or c in '-_' for c in args.trial_id):
        p.error('trial-id must contain only letters, digits, - or _')
    validate_sources()
    from tasks.ab_return_home import load_goals, stop_both, prepare_b
    load_goals()  # reject missing/stale home calibration BEFORE motion
    log_dir = DEFAULT_LOG_DIR
    events_path = log_dir / f'{args.trial_id}.jsonl'
    if events_path.exists():
        p.error(f'Trial ID already exists: {events_path} (never overwrite experiment data)')
    b_cfg = json.loads((DATA / 'robot_b_auto_v4_config.json').read_text(encoding='utf-8'))
    row = {key: '' for key in FIELDS}
    row.update(trial_id=args.trial_id, strategy='S1_HOME', delivery_status='NOT_DONE', home_status='NOT_STARTED',
               utc_started=datetime.now(timezone.utc).isoformat(),
               status='INCOMPLETE', physical_success='unknown',
               manual_interventions='unknown',
               handoff_clearance_px=args.a_clearance_px,
               b_a_clearance_px=b_cfg.get('a_robot_clearance_px', ''))
    event(events_path, 'TRIAL_START', trial_id=args.trial_id, strategy='S1_HOME')
    stage = 'A'
    try:
        print('\nCHECK: one block; both robots at calibrated home; both return corridors and table clear.')
        print('SUPERVISE BOTH ROBOTS; keep physical motor power cutoff available.')
        if not args.non_interactive:
            input('Press ENTER to begin A (Ctrl+C aborts): ')
        stop_both()
        prepare_b(False)
        if run_stage('A', events_path) != 0 or not first(load_events(events_path), 'A_DONE'):
            raise RuntimeError('A FAILED OR DID NOT COMPLETE VERIFIED RETREAT')
        stage = 'HANDOFF'
        gate(events_path, args.gate_timeout, args.a_clearance_px,
             show_window=not args.no_gate_window)
        stage = 'B'
        if run_stage('B', events_path) != 0 or not first(load_events(events_path), 'B_PHASE', 'DONE'):
            raise RuntimeError('B DID NOT COMPLETE ITS ORIGINAL AUTO SEQUENCE')
        row['delivery_status'] = 'CONTROLLER_DONE'
        event(events_path, 'TRIAL_CONTROLLER_DONE')
        stage = 'HOME'
        row['home_status'] = 'RUNNING'
        event(events_path, 'HOME_START')
        # B DONE already requires magnet OFF and lift HOME. No automatic
        # de-energizing a potentially suspended load during the reset.
        code = subprocess.run([sys.executable, '-m', 'tasks.ab_return_home',
                               '--order', args.home_order], cwd=str(ROOT), check=False).returncode
        if code != 0:
            raise RuntimeError('Return home failed or aborted')
        event(events_path, 'HOME_DONE')
        row['home_status'] = 'DONE'
        row['status'] = 'CONTROLLER_DONE'
    except (KeyboardInterrupt, Exception) as exc:
        row['status'] = 'FAILED_OR_ABORTED'
        if stage == 'HOME': row['home_status'] = 'FAILED_OR_ABORTED'
        row['failure_stage'] = stage
        row['failure_reason'] = f'{type(exc).__name__}: {exc}'
        event(events_path, 'TRIAL_ABORT', stage=stage, reason=row['failure_reason'])
        print('AB HOLD:', row['failure_reason'])
        try:
            stop_both()
        except Exception as stop_exc:
            event(events_path, 'STOP_UNCONFIRMED', reason=str(stop_exc))
        print('Verify both robots are stopped. If any stop is unconfirmed, CUT MOTOR POWER.')
    finally:
        events = load_events(events_path)
        summarize(events, row)
        row['home_s'] = delta(first(events, 'HOME_DONE'), first(events, 'HOME_START'))
        row['cycle_total_s'] = delta(first(events, 'HOME_DONE'), first(events, 'A_MISSION_START'))
        if not args.non_interactive:
            print('\nResearch annotation (do not infer physical success from DONE):')
            response = input('Block physically placed at D? [y/n/u=unknown]: ').strip().lower()
            row['physical_success'] = {'y': 'yes', 'n': 'no'}.get(response, 'unknown')
            response = input('Number of manual interventions [integer or blank=unknown]: ').strip()
            if response.isdigit():
                row['manual_interventions'] = int(response)
            row['notes'] = input('Notes (optional): ').strip()
        append_csv(log_dir / 'ab_home_trials.csv', row)
        event(events_path, 'TRIAL_LOG_SAVED', status=row['status'])
        print('\nCSV:', log_dir / 'ab_home_trials.csv')
        print('EVENTS:', events_path)
        print('STATUS:', row['status'], '| physical success:', row['physical_success'])
    return 0 if row['status'] == 'CONTROLLER_DONE' else 2


if __name__ == '__main__':
    sys.exit(main())
