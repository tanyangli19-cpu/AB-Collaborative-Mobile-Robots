"""AB V1.0 subprocess adapter: no edits to the tested A/B algorithms.

Called by ab_sequential_v1.py, not directly. Each stage owns the camera exclusively.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def write_event(path: Path, event: str, **details):
    record = {'event': event, 't': time.monotonic(),
              'utc': datetime.now(timezone.utc).isoformat(), **details}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as fp:
        fp.write(json.dumps(record, ensure_ascii=False) + '\n')
    print('AB EVENT:', event, details, flush=True)


def run_a(path: Path) -> int:
    import cv2
    a = importlib.import_module('tasks.auto_push_circle_stage3129')
    original_key = cv2.waitKey
    original_tick = a.AutonomousMission.tick
    original_begin = a.AutonomousMission.begin
    original_start = a.MultiGroupRunner.start
    original_runner_tick = a.MultiGroupRunner.tick
    flags = {'start_sent': False, 'done': False, 'fault': False, 'reason': ''}
    last_states = {'mission': None}

    def key_adapter(delay):
        if flags['done'] or flags['fault']:
            return ord('q')
        if not flags['start_sent']:
            flags['start_sent'] = True
            return ord('t')
        return original_key(delay)

    def begin_adapter(self, runner, retreat):
        original_begin(self, runner, retreat)
        if self.state == 'SCAN':
            write_event(path, 'A_MISSION_START')

    def start_adapter(self, groups, robot, width, height):
        was_locked = self.lock_active
        original_start(self, groups, robot, width, height)
        if self.lock_active and not was_locked:
            pos = None
            if robot is not None:
                body = a.base.chassis_pose(robot, self.controller.task.geometry)
                pos = [round(float(body['x']), 2), round(float(body['y']), 2)]
            write_event(path, 'A_WORK_START', a_start_xy=pos,
                        target_xy=[round(float(v), 2) for v in self.anchor])

    def runner_tick_adapter(self, groups, robot, mask, width, height):
        previous = self.controller.mode
        original_runner_tick(self, groups, robot, mask, width, height)
        if previous != 'PUSH' and self.controller.mode == 'PUSH':
            write_event(path, 'A_PUSH_START')

    def tick_adapter(self, runner, retreat, groups, robot, robots, width, height, mask):
        # Intercept ONLY the post-retreat transition. The tested six-pulse
        # retreat and its camera verification have already completed.
        if self.state == 'RETREAT' and retreat.state == 'DONE':
            if not runner.controller.task.stop_checked():
                flags['fault'] = True
                flags['reason'] = 'A FINAL STOP FAILED'
                write_event(path, 'A_FAULT', reason=flags['reason'])
                return
            runner.stop('AB ONE-BLOCK FINISHED - NO RESCAN')
            if runner.controller.mode == 'FAULT':
                flags['fault'] = True
                flags['reason'] = 'A RESET STOP FAILED'
                write_event(path, 'A_FAULT', reason=flags['reason'])
                return
            self.state = 'COMPLETE'
            self.message = 'AB A READY - ONE BLOCK; NO RESCAN'
            write_event(path, 'A_DONE', reverse_pulses=retreat.pulses,
                        reverse_progress_px=round(float(retreat.progress), 2),
                        a_stop_confirmed=True)
            flags['done'] = True
            return
        before = self.state
        original_tick(self, runner, retreat, groups, robot, robots, width, height, mask)
        if before != self.state:
            if self.state == 'RETREAT':
                write_event(path, 'A_RETREAT_START')
            elif self.state == 'HOLD':
                flags['fault'] = True
                flags['reason'] = self.message
                write_event(path, 'A_FAULT', reason=self.message)
        if self.state in ('SCAN', 'WORK', 'RETREAT') and (
                runner.controller.mode in ('HOLD', 'FAULT') or
                retreat.state in ('HOLD', 'FAULT')):
            flags['fault'] = True
            flags['reason'] = (f'A CONTROLLER {runner.controller.mode}: {runner.controller.message} '
                               f'| RETREAT {retreat.state}: {retreat.message}')
            write_event(path, 'A_FAULT', reason=flags['reason'])

    cv2.waitKey = key_adapter
    a.AutonomousMission.begin = begin_adapter
    a.AutonomousMission.tick = tick_adapter
    a.MultiGroupRunner.start = start_adapter
    a.MultiGroupRunner.tick = runner_tick_adapter
    try:
        a.main()
    except Exception as exc:
        write_event(path, 'A_FAULT', reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        cv2.waitKey = original_key
        a.AutonomousMission.begin = original_begin
        a.AutonomousMission.tick = original_tick
        a.MultiGroupRunner.start = original_start
        a.MultiGroupRunner.tick = original_runner_tick
    if flags['done'] and not flags['fault']:
        return 0
    write_event(path, 'A_EXIT_INCOMPLETE', reason=flags['reason'] or 'A window closed / user quit')
    return 2


def run_b(path: Path) -> int:
    import cv2
    b = importlib.import_module('test_b_full_auto_handoff_v4_4_drop_optimized')
    original_key = cv2.waitKey
    original_load = b.load_auto_config
    original_phase = b.set_phase
    original_abort = b.abort_auto
    flags = {'done': False, 'fault': False, 'reason': ''}

    def key_adapter(delay):
        if flags['done'] or flags['fault']:
            return ord('q')
        return original_key(delay)

    def load_adapter():
        config = original_load()
        # In-memory only. Original JSON and B algorithm are untouched.
        config['auto_arm_on_start'] = True
        return config

    def phase_adapter(state, phase):
        original_phase(state, phase)
        write_event(path, 'B_PHASE', phase=phase)
        if phase == 'DONE':
            flags['done'] = True

    def abort_adapter(state, reason, hard_fault=False):
        original_abort(state, reason, hard_fault)
        flags['fault'] = True
        flags['reason'] = reason
        write_event(path, 'B_FAULT', reason=reason, hard_fault=bool(hard_fault))

    cv2.waitKey = key_adapter
    b.load_auto_config = load_adapter
    b.set_phase = phase_adapter
    b.abort_auto = abort_adapter
    write_event(path, 'B_PROCESS_START')
    try:
        b.main()
    except Exception as exc:
        write_event(path, 'B_FAULT', reason=f'{type(exc).__name__}: {exc}', hard_fault=True)
        raise
    finally:
        cv2.waitKey = original_key
        b.load_auto_config = original_load
        b.set_phase = original_phase
        b.abort_auto = original_abort
    if flags['done'] and not flags['fault']:
        return 0
    write_event(path, 'B_EXIT_INCOMPLETE', reason=flags['reason'] or 'B window closed / user quit')
    return 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('A', 'B'))
    parser.add_argument('--events', required=True, type=Path)
    args = parser.parse_args()
    return run_a(args.events) if args.stage == 'A' else run_b(args.events)


if __name__ == '__main__':
    sys.exit(main())
