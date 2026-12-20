"""S2 adapter. Reuses the PROVEN S1 A/B stage runner with minimal hooks.

A's single camera loop already receives ArUco IDs 0 and 2. We insert the B
pre-position controller into that existing loop, so there is NO second camera.
B's original V4.4 pickup/delivery is reused after A has verified retreat.
"""
from __future__ import annotations

import argparse
import json
import importlib
import math
import time
import sys
from pathlib import Path

from tasks import ab_stage_runner as original
from tasks.ab_preposition_v2 import BPreposition

ROOT = Path(__file__).resolve().parents[1]


def run_a(path: Path, config_path: Path, live: bool, trigger: str,
          finish_to_p: bool = False) -> int:
    a = importlib.import_module('tasks.auto_push_circle_stage3129')
    original_tick = a.AutonomousMission.tick
    original_runner_tick = a.MultiGroupRunner.tick
    original_evaluate = a.PushLaneCompletion.evaluate
    original_start_push = a.base.PushTask.start_push
    # This is the S2 A-process only. S1 and the underlying A source stay intact.
    if not hasattr(a.base, 'PUSH_PULSE_SEC'):
        raise RuntimeError('S2 W GUARD: A push pulse constant missing; no movement permitted')
    normal_push_pulse = float(a.base.PUSH_PULSE_SEC)
    slow_push_pulse = min(normal_push_pulse, 0.06)
    last_w_log = {'step': None, 'at': 0.0}
    prep = BPreposition(
        ROOT, config_path,
        lambda name, **kw: original.write_event(path, name, **kw),
        live=live, start_trigger=trigger,
    )

    def tick_with_preposition(self, runner, retreat, groups, robot, robots,
                              width, height, mask):
        # First perform A's normal, unmodified task update.
        original_tick(self, runner, retreat, groups, robot, robots,
                      width, height, mask)
        if self.state == 'HOLD':
            prep.stop('A MISSION HOLD')
            return
        if self.state not in ('WORK', 'RETREAT'):
            return
        if trigger == 'A_WORK_START':
            allow_start = bool(runner.lock_active)
        else:
            allow_start = bool(runner.controller.mode == 'PUSH' or
                               (prep.state != 'IDLE' and self.state == 'RETREAT'))
        if prep.state == 'IDLE' and not allow_start:
            return
        try:
            prep.step(robots)
        except Exception:
            # Stop A on any B pre-position failure; do not continue blindly.
            try:
                stopped = a.base.stop()
            except Exception as exc:
                print('[S2] A STOP EXCEPTION:', exc)
                stopped = False
            if not stopped:
                print('[S2] A STOP UNCONFIRMED - CUT MOTOR POWER')
            try:
                prep.stop('PREPOSITION EXCEPTION', error=True)
            except Exception as exc:
                print('[S2] B STOP UNCONFIRMED - CUT MOTOR POWER:', exc)
            raise
        if prep.state == 'FAULT':
            if not a.base.stop():
                print('[S2] A STOP UNCONFIRMED - CUT MOTOR POWER')
            raise RuntimeError('B PREPOSITION FAULT: check log and robot STOP')

    def guarded_start_push(self, robot, mask, width, height):
        """Check the W target immediately before EVERY physical push pulse.

        The one-group controller may transition PUSH_VERIFY -> PUSH_READY ->
        start_push() inside ONE tick. A guard around MultiGroupRunner.tick()
        alone therefore misses almost every pulse after the first one.
        This inherited PushTask.start_push hook executes at the motor boundary.
        """
        if self.state not in ('POSE_READY', 'PUSH_READY'):
            return original_start_push(self, robot, mask, width, height)
        if self.heading is None or self.zone is None:
            self.hold('S2 W GUARD: NO PUSH HEADING/ZONE - INSPECT')
            return
        anchor = self.tracked_red if self.tracked_red is not None else self.locked_block
        if anchor is None:
            self.hold('S2 W GUARD: NO TRACKED RED ANCHOR - INSPECT')
            return
        red, why = a.base.track_red(mask, anchor)
        if red is None:
            # The original controller also denies a push without valid vision.
            return original_start_push(self, robot, mask, width, height)
        cx, cy, radius = self.zone
        x, y = (float(v) for v in red['center'])
        distance_to_w = math.hypot(x-cx, y-cy)
        rad = math.radians(float(self.heading))
        ux, uy = math.cos(rad), math.sin(rad)
        signed_past_w = (x-cx)*ux + (y-cy)*uy
        inside = a.block_inside_circle({'box': red['box']}, self.zone)
        if not inside and signed_past_w > 0.0:
            reason = ('S2 W OVERSHOOT GUARD: red centre past W along push heading '
                      f'by {signed_past_w:.1f}px; inspect before moving')
            original.write_event(path, 'A_W_OVERSHOOT_GUARD',
                                 signed_past_w_px=round(signed_past_w, 1),
                                 block_xy=[round(x, 1), round(y, 1)])
            self.hold(reason)  # checked STOP; fail closed
            return
        # Short pulses are selected at the actual start_push motor boundary.
        # This is deliberately conservative, NOT a calibrated stopping model.
        pulse = normal_push_pulse
        if distance_to_w <= radius + 115.0:
            pulse = min(pulse, 0.035)
        if distance_to_w <= radius + 55.0:
            pulse = min(pulse, 0.025)
        original.write_event(path, 'A_W_PREPUSH',
                             step=int(self.push_steps)+1,
                             block_xy=[round(x, 1), round(y, 1)],
                             distance_to_w_px=round(distance_to_w, 1),
                             signed_past_w_px=round(signed_past_w, 1),
                             inside_w=bool(inside),
                             previous_red_move_px=round(float(self.last_red_move), 1),
                             push_pulse_s=round(pulse, 3))
        if pulse < normal_push_pulse:
            print(f'[S2 W APPROACH] before push {self.push_steps+1}: '
                  f'block_to_W={distance_to_w:.1f}px; pulse={pulse:.3f}s',
                  flush=True)
        before = float(a.base.PUSH_PULSE_SEC)
        a.base.PUSH_PULSE_SEC = pulse
        try:
            return original_start_push(self, robot, mask, width, height)
        finally:
            a.base.PUSH_PULSE_SEC = before

    def w_evaluate_logged(self, mask, robot, geometry, push_steps):
        decision, diag = original_evaluate(self, mask, robot, geometry, push_steps)
        now = time.monotonic()
        if (push_steps != last_w_log['step'] or decision != 'WAIT'
                or now - last_w_log['at'] >= 0.3):
            print(f'[S2 W CHECK] step={push_steps} decision={decision} | {diag}',
                  flush=True)
            last_w_log.update(step=push_steps, at=now)
        return decision, diag

    def w_guard_runner_tick(self, groups, robot, mask, width, height):
        task = self.controller.task
        pulse = normal_push_pulse
        if (self.controller.mode == 'PUSH'
                and task.state in ('PUSH_READY', 'POSE_READY')
                and robot is not None):
            if task.tracked_red is not None:
                anchor = task.tracked_red
            elif task.locked_block is not None:
                anchor = task.locked_block
            else:
                anchor = self.anchor
            target, _ = a.shortest_match(groups, anchor)
            if target is not None:
                cx, cy, radius = self.zone
                x, y = target['center']
                distance_to_w = math.hypot(x - cx, y - cy)
                # A shorter, still bounded pulse near W reduces the chance of
                # stepping across the small fully-inside completion region.
                if distance_to_w <= radius + 115.0:
                    pulse = slow_push_pulse
                    print(f'[S2 W APPROACH] block_to_W={distance_to_w:.1f}px '
                          f'push_pulse={pulse:.3f}s', flush=True)
                guard = self.merge_guard
                if guard.direction is not None:
                    ux, uy = guard.direction
                    signed_past_w = (x - cx) * ux + (y - cy) * uy
                    # Do not keep pushing a block that has already passed the
                    # W centre but is still NOT fully inside the circle.
                    if (signed_past_w > 20.0
                            and not a.block_inside_circle({'box': target['box']}, self.zone)):
                        reason = (f'S2 W OVERSHOOT GUARD - block past W centre '
                                  f'{signed_past_w:.1f}px, not fully inside; inspect')
                        print('[S2 W STOP]', reason, flush=True)
                        self.controller.hold(reason)  # checked motor STOP
                        if self.controller.mode == 'FAULT':
                            print('[S2 W STOP] STOP NOT CONFIRMED - CUT MOTOR POWER',
                                  flush=True)
                        original.write_event(path, 'A_W_OVERSHOOT_GUARD',
                                             signed_past_w_px=round(signed_past_w, 1),
                                             block_xy=[round(x, 1), round(y, 1)])
                        self.lock_active = False
                        return
        # A's original controller remains responsible for all movement,
        # STOP, verification, completion, and target-recovery decisions.
        a.base.PUSH_PULSE_SEC = pulse
        try:
            original_runner_tick(self, groups, robot, mask, width, height)
        finally:
            a.base.PUSH_PULSE_SEC = normal_push_pulse

    a.AutonomousMission.tick = tick_with_preposition
    a.MultiGroupRunner.tick = w_guard_runner_tick
    a.PushLaneCompletion.evaluate = w_evaluate_logged
    a.base.PushTask.start_push = guarded_start_push
    code = 2
    try:
        code = original.run_a(path)
    finally:
        a.AutonomousMission.tick = original_tick
        a.MultiGroupRunner.tick = original_runner_tick
        a.PushLaneCompletion.evaluate = original_evaluate
        a.base.PushTask.start_push = original_start_push
        a.base.PUSH_PULSE_SEC = normal_push_pulse
        # The original A process has closed the camera and verified A STOP.
        # For S2-P only, pause B with a checked STOP, then let the next
        # process reopen the camera and finish P. Legacy S2 is unchanged.
        if code == 0 and live and finish_to_p and prep.state == 'RUNNING':
            prep.pause('A VERIFIED RETREAT FINISHED')
        else:
            prep.stop('A STAGE FINISHED', error=(code != 0 and prep.state == 'RUNNING'))
    if prep.state == 'FAULT':
        return 2
    return code


def run_finish_p(path: Path, config_path: Path, post_a_timeout_s: float) -> int:
    """Finish B->P after A exits, using a new EXCLUSIVE camera owner.

    No blind movement across the process boundary. Resume only from a
    recorded PAUSED event and recheck B STOP, lift HOME and magnet OFF.
    """
    import cv2
    from config import CAMERA_ID, FRAME_WIDTH, FRAME_HEIGHT, CAMERA_FPS, ROBOT_NAMES
    from vision.camera import open_camera
    from vision.aruco_detector import ArucoRobotDetector
    from tasks.ab_preposition_v2 import dist

    events = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
              if line.strip()]
    first = lambda name: next((e for e in events if e['event'] == name), None)
    a_done = first('A_DONE')
    if not a_done:
        raise RuntimeError('P FINISH DENIED: A verified retreat is missing')
    start_event = first('B_PREPOSITION_START')
    paused_event = first('B_PREPOSITION_PAUSED')
    if not start_event or not paused_event or not start_event.get('live'):
        raise RuntimeError('P FINISH DENIED: missing LIVE start and checked pause')
    if not (float(start_event['t']) <= float(a_done['t']) <= float(paused_event['t'])):
        raise RuntimeError('P FINISH DENIED: inconsistent stage event order')
    if any(e['event'] in ('B_PREPOSITION_FAULT', 'B_PREPOSITION_DONE',
                         'B_PREPOSITION_PARTIAL', 'B_PREPOSITION_RESUMED',
                         'TRIAL_ABORT', 'HANDOFF_READY', 'B_PROCESS_START',
                         'TRIAL_CONTROLLER_DONE') for e in events):
        raise RuntimeError('P FINISH DENIED: trial already advanced, failed or resumed')
    if not 0 < post_a_timeout_s <= 60:
        raise ValueError('post-A timeout must be between 0 and 60 seconds')

    prep = BPreposition(ROOT, config_path,
                        lambda name, **kw: original.write_event(path, name, **kw),
                        live=True, start_trigger='POST_A_FINISH')
    if ([float(x) for x in start_event['b_wait_point_px']] != list(prep.point)
            or [float(x) for x in start_event['w']] != list(prep.w)):
        raise RuntimeError('P FINISH DENIED: P or W config changed since A stage')
    camera = None
    window = 'S2-P: B finish to P (Q=ABORT)'
    window_open = False
    try:
        # Check B stationary and safe BEFORE starting the new camera loop.
        prep.resume(original_start_t=start_event['t'],
                    completed_steps=paused_event['steps'])
        camera = open_camera(CAMERA_ID, FRAME_WIDTH, FRAME_HEIGHT, CAMERA_FPS)
        detector = ArucoRobotDetector(ROBOT_NAMES)
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        window_open = True
        stage_started = time.monotonic()
        a_anchor = None
        while True:
            if time.monotonic() - stage_started >= post_a_timeout_s:
                prep.stop('POST-A P ARRIVAL TIMEOUT')
                break
            ok, raw = camera.read()
            if not ok:
                raise RuntimeError('P FINISH CAMERA READ FAILED')
            if raw.shape[1] != FRAME_WIDTH or raw.shape[0] != FRAME_HEIGHT:
                raise RuntimeError('P FINISH CAMERA RESOLUTION CHANGED')
            frame, robots = detector.detect(raw.copy())
            a_marker = robots.get(0)
            if a_marker is not None:
                a_xy = (float(a_marker['x']), float(a_marker['y']))
                if a_anchor is None:
                    a_anchor = a_xy
                elif dist(a_anchor, a_xy) > 20.0:
                    prep.stop('A MOVED DURING POST-A P FINISH', error=True)
                    raise RuntimeError('P FINISH ABORT: A moved after verified retreat')
            prep.step(robots)  # Existing W, A/B, ArUco and bounded-pulse guards.
            cv2.circle(frame, tuple(map(int, prep.point)), int(prep.arrival_px),
                       (0, 255, 255), 2)
            cv2.circle(frame, tuple(map(int, prep.w[:2])), int(prep.w[2]),
                       (0, 200, 0), 2)
            cv2.putText(frame, f'B->P {prep.state} | steps {prep.step_count}/{prep.max_steps}',
                        (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, 'Q/ESC = STOP and ABORT', (12, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                raise KeyboardInterrupt('User aborted P finish')
            if prep.state in ('FINISHED', 'FAULT', 'INCOMPLETE'):
                break
        if prep.state != 'FINISHED':
            raise RuntimeError(f'B DID NOT REACH P: {prep.state}')
        return 0
    except BaseException as exc:
        # Never leave a moving B when vision or the supervising process exits.
        if prep.state == 'RUNNING':
            try:
                prep.stop(f'P FINISH ABORT: {type(exc).__name__}', error=True)
            except Exception as stop_exc:
                original.write_event(path, 'B_PREPOSITION_FAULT',
                                     reason=f'B STOP UNCONFIRMED: {stop_exc}',
                                     steps=prep.step_count)
                print('[S2-P] B STOP UNCONFIRMED - CUT MOTOR POWER', flush=True)
        elif prep.state == 'IDLE':
            original.write_event(path, 'B_PREPOSITION_FAULT',
                                 reason=f'P FINISH INITIALIZATION FAILED: {exc}',
                                 steps=0)
        raise
    finally:
        if camera is not None:
            camera.release()
        if window_open:
            cv2.destroyWindow(window)


def run_b(path: Path) -> int:
    """Use A's exact circular W region as B's authoritative pickup ROI.

    In-memory monkeypatch only: original B code, B config JSON and S1 are
    unchanged. The old rectangle drawing is now a bounding box of the circle.
    """
    import math
    import numpy as np
    from control.push_planner import w_zone, block_inside_circle

    b = importlib.import_module('test_b_full_auto_handoff_v4_4_drop_optimized')
    zone = w_zone(b.WIDTH, b.HEIGHT)
    cx, cy, radius = zone
    old_candidate = b.candidate_in_handoff
    old_near = b.a_near_handoff
    old_load = b.load_auto_config

    def circle_candidate(groups, rect):
        choices = [np.asarray(g['center'], dtype=float) for g in groups
                   if block_inside_circle(g, zone)]
        return choices[0] if len(choices) == 1 else None

    def circle_near(a_center, block_point, rect, clearance):
        # Unlike B-only demos, an AB trial requires A's marker to be visible.
        if a_center is None:
            return True
        near_w = math.dist(a_center, (cx, cy)) < radius + 35.0
        near_object = (block_point is not None and
                       math.dist(a_center, block_point) < clearance)
        return bool(near_w or near_object)

    def load_config_with_circle():
        cfg = old_load()
        cfg['handoff_rect'] = [cx-radius, cy-radius, cx+radius, cy+radius]
        return cfg

    b.candidate_in_handoff = circle_candidate
    b.a_near_handoff = circle_near
    b.load_auto_config = load_config_with_circle
    original.write_event(path, 'B_CIRCULAR_HANDOFF_CONFIG', w=list(zone))
    try:
        return original.run_b(path)
    finally:
        b.candidate_in_handoff = old_candidate
        b.a_near_handoff = old_near
        b.load_auto_config = old_load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('A', 'P', 'B'))
    parser.add_argument('--events', required=True, type=Path)
    parser.add_argument('--preposition-config', type=Path,
                        default=ROOT/'data'/'b_preposition_v2.json')
    parser.add_argument('--enable-preposition', action='store_true')
    parser.add_argument('--finish-to-p', action='store_true')
    parser.add_argument('--post-a-timeout', type=float, default=20.0)
    parser.add_argument('--trigger', choices=('A_PUSH_START','A_WORK_START'),
                        default='A_PUSH_START')
    args = parser.parse_args()
    if args.stage == 'A':
        return run_a(args.events, args.preposition_config,
                     args.enable_preposition, args.trigger, args.finish_to_p)
    if args.stage == 'P':
        if not args.enable_preposition or not args.finish_to_p:
            parser.error('P stage requires --enable-preposition --finish-to-p')
        return run_finish_p(args.events, args.preposition_config,
                            args.post_a_timeout)
    return run_b(args.events)


if __name__ == '__main__':
    sys.exit(main())
