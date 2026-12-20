"""S2 experimental AB coordination with B pre-positioning during A.

Keeps S1 intact. Reuses S1 safety handoff gate, logger and summarizer.
Do NOT interpret --preview's sequential physical result as an S2 result.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from tasks import ab_sequential_v1 as s1

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
EXTRA_FIELDS = [
    'preposition_mode', 'preposition_trigger', 'b_wait_x_px', 'b_wait_y_px',
    'b_preposition_s', 'b_preposition_steps', 'b_preposition_outcome',
]
FIELDS = s1.FIELDS + EXTRA_FIELDS


def run_stage(stage, path, cfg, live, trigger, *, finish_to_p=False, post_a_timeout=20.0):
    cmd = [sys.executable, '-m', 'tasks.ab_stage_runner_v2', stage,
           '--events', str(path), '--preposition-config', str(cfg),
           '--trigger', trigger]
    if live:
        cmd.append('--enable-preposition')
    if finish_to_p:
        cmd.extend(['--finish-to-p', '--post-a-timeout', str(post_a_timeout)])
    print('\n=== S2 ROBOT', stage, '| B preposition live:', live, '===', flush=True)
    code = subprocess.run(cmd, cwd=str(ROOT), check=False).returncode
    print('=== S2 ROBOT', stage, 'EXIT', code, '===', flush=True)
    return code


def summarize(events, row):
    s1.summarize(events, row)
    start = s1.first(events, 'B_PREPOSITION_START')
    end = (s1.first(events, 'B_PREPOSITION_DONE') or
           s1.first(events, 'B_PREPOSITION_PARTIAL') or
           s1.first(events, 'B_PREPOSITION_FAULT') or
           s1.first(events, 'B_PREPOSITION_PREVIEW_DONE') or
           s1.first(events, 'B_PREPOSITION_PAUSED'))
    row['b_preposition_s'] = s1.delta(end, start)
    row['b_preposition_steps'] = end.get('steps','') if end else ''
    row['b_preposition_outcome'] = end['event'] if end else 'NOT_STARTED'


def save_csv(path, row):
    # Separate S2 CSV prevents changing the tested S1 CSV's existing header.
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open('a', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({k:row.get(k,'') for k in FIELDS})


def main():
    parser = argparse.ArgumentParser(description='AB S2: anticipated B pre-position')
    parser.add_argument('--trial-id', required=True)
    parser.add_argument('--enable-preposition', action='store_true',
                        help='EXPERIMENTAL: explicitly permit B motors during A')
    parser.add_argument('--finish-to-p', action='store_true',
                        help='S2-P: after A DONE, finish B->P before pickup')
    parser.add_argument('--post-a-timeout', type=float, default=20.0,
                        help='Maximum extra seconds for B to finish P after A DONE')
    parser.add_argument('--preposition-config', type=Path,
                        default=DATA/'b_preposition_v2.json')
    parser.add_argument('--trigger', choices=('A_PUSH_START','A_WORK_START'),
                        default='A_PUSH_START')
    parser.add_argument('--a-clearance-px', type=float, default=100.0)
    parser.add_argument('--gate-timeout', type=float, default=30.0)
    parser.add_argument('--non-interactive', action='store_true')
    parser.add_argument('--no-gate-window', action='store_true')
    args = parser.parse_args()
    if args.finish_to_p and not args.enable_preposition:
        parser.error('--finish-to-p requires --enable-preposition')
    if args.finish_to_p and not 0 < args.post_a_timeout <= 60:
        parser.error('--post-a-timeout must be 0-60 seconds')
    if args.enable_preposition and args.non_interactive:
        parser.error('Live S2 requires supervised confirmation; remove --non-interactive')
    if not args.trial_id or not all(c.isalnum() or c in '-_' for c in args.trial_id):
        parser.error('Invalid trial-id')
    s1.validate_sources()
    if not args.preposition_config.exists():
        parser.error('Missing S2 wait point config: '+str(args.preposition_config))
    cfg = json.loads(args.preposition_config.read_text(encoding='utf-8'))
    if not isinstance(cfg.get('b_wait_point_px'), list):
        parser.error('Set B wait point first using choose_b_wait_point_v2.py')
    log_dir = s1.DEFAULT_LOG_DIR
    events_path = log_dir/f'{args.trial_id}.jsonl'
    if events_path.exists():
        parser.error('Trial already exists (never overwrite): '+str(events_path))
    b_cfg = json.loads((DATA/'robot_b_auto_v4_config.json').read_text(encoding='utf-8'))
    strategy = ('S2_P_FINISH' if args.finish_to_p else
                ('S2' if args.enable_preposition else 'S2_PREVIEW'))
    row = {k:'' for k in FIELDS}
    row.update(trial_id=args.trial_id, strategy=strategy,
               utc_started=datetime.now(timezone.utc).isoformat(),
               status='INCOMPLETE', physical_success='unknown',
               manual_interventions='unknown',
               handoff_clearance_px=args.a_clearance_px,
               b_a_clearance_px=b_cfg.get('a_robot_clearance_px',''),
               preposition_mode='LIVE' if args.enable_preposition else 'PREVIEW',
               preposition_trigger=args.trigger,
               b_wait_x_px=cfg['b_wait_point_px'][0],
               b_wait_y_px=cfg['b_wait_point_px'][1])
    s1.event(events_path, 'TRIAL_START', trial_id=args.trial_id,
             strategy=strategy, preposition_live=args.enable_preposition)
    stage = 'A'
    try:
        print('\n[S2] Original A and B algorithms are unchanged.')
        print('[S2] One camera owner at a time: A, optional P-finish, gate, B.')
        print('[S2] Experimental B preposition live:', args.enable_preposition)
        print('[S2] SUPERVISE BOTH ROBOTS. Verify motor watchdog and physical power cutoff.')
        if not args.non_interactive:
            input('Verify clear table and BOTH robots stopped, then press Enter: ')
        if run_stage('A', events_path, args.preposition_config,
                     args.enable_preposition, args.trigger,
                     finish_to_p=args.finish_to_p,
                     post_a_timeout=args.post_a_timeout) != 0:
            raise RuntimeError('A stage failed or B preposition fault')
        events = s1.load_events(events_path)
        if not s1.first(events, 'A_DONE'):
            raise RuntimeError('A DID NOT COMPLETE VERIFIED RETREAT')
        if args.enable_preposition and not s1.first(events, 'B_PREPOSITION_START'):
            raise RuntimeError('B PREPOSITION NEVER STARTED')
        if s1.first(events, 'B_PREPOSITION_FAULT'):
            raise RuntimeError('B PREPOSITION FAULT: NO B PICKUP ALLOWED')
        if args.finish_to_p:
            if s1.first(events, 'B_PREPOSITION_PARTIAL'):
                raise RuntimeError('B PREPOSITION INCOMPLETE BEFORE A FINISHED')
            if not s1.first(events, 'B_PREPOSITION_DONE'):
                if not s1.first(events, 'B_PREPOSITION_PAUSED'):
                    raise RuntimeError('B PREPOSITION NOT PAUSED SAFELY')
                stage = 'P_FINISH'
                if run_stage('P', events_path, args.preposition_config,
                             args.enable_preposition, args.trigger,
                             finish_to_p=True,
                             post_a_timeout=args.post_a_timeout) != 0:
                    raise RuntimeError('B COULD NOT SAFELY FINISH TO P')
                events = s1.load_events(events_path)
                if not s1.first(events, 'B_PREPOSITION_DONE'):
                    raise RuntimeError('B P ARRIVAL NOT VERIFIED')
                if s1.first(events, 'B_PREPOSITION_FAULT'):
                    raise RuntimeError('B P FINISH FAULT')
        stage = 'HANDOFF'
        # Original gate already checks the authoritative A circular W.
        # It retains the legacy B rectangular exclusion as an EXTRA precaution.
        s1.gate(events_path, args.gate_timeout, args.a_clearance_px,
                show_window=not args.no_gate_window)
        stage = 'B'
        if run_stage('B', events_path, args.preposition_config,
                     args.enable_preposition, args.trigger) != 0:
            raise RuntimeError('B original V4.4 failed / did not complete')
        if not s1.first(s1.load_events(events_path), 'B_PHASE', 'DONE'):
            raise RuntimeError('B DID NOT REACH CONTROLLER DONE')
        row['status'] = 'CONTROLLER_DONE'
        s1.event(events_path, 'TRIAL_CONTROLLER_DONE')
    except (KeyboardInterrupt, Exception) as exc:
        row['status'] = 'FAILED_OR_ABORTED'
        row['failure_stage'] = stage
        row['failure_reason'] = f'{type(exc).__name__}: {exc}'
        s1.event(events_path, 'TRIAL_ABORT', stage=stage, reason=row['failure_reason'])
        print('[S2] ABORT:', row['failure_reason'])
        print('[S2] Verify A/B motor STOP physically. CUT MOTOR POWER if not confirmed.')
    finally:
        summarize(s1.load_events(events_path), row)
        if not args.non_interactive:
            print('\nRecord PHYSICAL outcome independently from controller DONE:')
            reply = input('Block physically placed at D? [y/n/u]: ').strip().lower()
            row['physical_success'] = {'y':'yes','n':'no'}.get(reply,'unknown')
            reply = input('Manual interventions [integer or blank]: ').strip()
            if reply.isdigit():
                row['manual_interventions'] = int(reply)
            row['notes'] = input('Notes: ').strip()
        save_csv(log_dir/'ab_trials_s2.csv', row)
        s1.event(events_path, 'TRIAL_LOG_SAVED', status=row['status'])
        print('EVENTS:', events_path)
        print('CSV:', log_dir/'ab_trials_s2.csv')
        print('STATUS:', row['status'], 'physical success:', row['physical_success'])
    return 0 if row['status']=='CONTROLLER_DONE' else 2


if __name__ == '__main__':
    sys.exit(main())
