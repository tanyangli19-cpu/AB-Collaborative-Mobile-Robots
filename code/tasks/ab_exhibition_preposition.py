"""Conservative B pre-positioning using A's EXISTING camera observations.

There is no second camera and no concurrent camera owner. The A program's
AutonomousMission.tick already receives the camera's robots dict for ID 0/2.
Exhibition adaptation of S2: locally timed motor pulses, chassis coordinates for both robots, independent config. The original research controller is unchanged.

NOTICE: This is an experimental S2 controller, not collision avoidance. Motor
pulses are short and always followed by a checked STOP. Use only on a clear,
supervised table with a verified Arduino drive watchdog and physical cutoff.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

from control import robot_b_client
from control.push_planner import w_zone


def dist(a, b):
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def point_to_segment(point, start, end):
    dx = float(end[0]) - float(start[0])
    dy = float(end[1]) - float(start[1])
    denom = dx * dx + dy * dy
    if denom < 1e-6:
        return dist(point, start)
    projection = ((float(point[0]) - start[0]) * dx +
                  (float(point[1]) - start[1]) * dy) / denom
    projection = max(0.0, min(1.0, projection))
    return dist(point, (start[0] + dx * projection,
                        start[1] + dy * projection))


def segment_separation(a, b, c, d):
    # Minimum segment separation, including the crossing case.
    def orient(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    o1, o2 = orient(a,b,c), orient(a,b,d)
    o3, o4 = orient(c,d,a), orient(c,d,b)
    if o1*o2 <= 0 and o3*o4 <= 0:
        return 0.0
    return min(point_to_segment(a,c,d), point_to_segment(b,c,d),
               point_to_segment(c,a,b), point_to_segment(d,a,b))


def wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0


def chassis_xy(marker, geometry):
    """Estimate B rotation center from its marker & existing calibrated offset."""
    theta = math.radians(float(marker['angle']))
    forward = (math.cos(theta), math.sin(theta))
    right = (-math.sin(theta), math.cos(theta))
    mf = float(geometry['marker_forward_offset_px'])
    mr = float(geometry['marker_right_offset_px'])
    return (float(marker['x']) - mf * forward[0] - mr * right[0],
            float(marker['y']) - mf * forward[1] - mr * right[1])


def read_status():
    raw = robot_b_client.status()
    if not raw:
        raise RuntimeError('B /status not reachable; cannot preposition')
    result = {}
    for line in raw.splitlines():
        if '=' in line:
            k, value = line.split('=', 1)
            result[k.strip()] = value.strip()
    return result


class ExhibitionPreposition:
    def __init__(self, project_root, cfg_path, write_event, *, live=False,
                 start_trigger='A_PUSH_START'):
        self.root = Path(project_root)
        self.config_path = Path(cfg_path)
        self.write_event = write_event
        self.live = live
        self.trigger = start_trigger
        self.cfg = json.loads(self.config_path.read_text(encoding='utf-8'))
        self.a_geometry = json.loads((self.root / "data" / "robot_geometry.json").read_text(encoding="utf-8"))
        self.geometry = json.loads((self.root / 'data' / 'robot_b_geometry.json').read_text(encoding='utf-8'))
        self.point = self.cfg.get('b_wait_point_px')
        self.state = 'IDLE'
        self.started = 0.0
        self.last_command_at = 0.0
        self.step_count = 0
        self.stable_count = 0
        self.last_pose_time = 0.0
        self.last_point = None
        self.last_heading = None
        self.last_action = None
        self.no_progress = 0
        self.done_logged = False
        self.moved = False
        self.reason = ''
        self.path_wait_reason = None
        self.path_wait_since = 0.0
        self.path_wait_last_stop = 0.0
        self.path_wait_last_log = 0.0
        if self.geometry.get('aruco_id') != 2:
            raise ValueError('B geometry must belong to marker ID 2')
        if not isinstance(self.point, list) or len(self.point) != 2:
            raise ValueError('Set b_wait_point_px=[x,y] using the wait-point selector before S2')
        self.point = tuple(float(v) for v in self.point)
        if not all(math.isfinite(v) for v in self.point):
            raise ValueError('Non-finite B wait point')
        self.w = w_zone(1280, 720)
        self.min_w_clearance = float(self.cfg.get('w_path_margin_px', 125))
        self.min_ab_clearance = float(self.cfg.get('ab_path_clearance_px', 220))
        self.a_route_clearance = float(self.cfg.get('a_route_clearance_px', 145))
        self.max_steps = int(self.cfg.get('max_steps', 85))
        self.max_seconds = float(self.cfg.get('max_seconds', 65))
        self.arrival_px = float(self.cfg.get('arrival_px', 30))
        self.cooldown_s = float(self.cfg.get('cooldown_s', 0.45))
        self.turn_pwm = int(self.cfg.get('turn_pwm', 85))
        self.drive_pwm = int(self.cfg.get('drive_pwm', 90))
        self.turn_pulse_s = float(self.cfg.get('turn_pulse_s', 0.025))
        self.drive_pulse_s = float(self.cfg.get('drive_pulse_s', 0.04))
        self.heading_tolerance_deg = float(self.cfg.get('heading_tolerance_deg', 12))
        if not 0.01 <= self.turn_pulse_s <= 0.055 or not 0.01 <= self.drive_pulse_s <= 0.07:
            raise ValueError('Unsafe B pulse duration in config')
        if not 40 <= self.turn_pwm <= 110 or not 40 <= self.drive_pwm <= 110:
            raise ValueError('Unsafe B PWM in config')
        if dist(self.point, self.w[:2]) <= self.w[2] + self.min_w_clearance + self.arrival_px:
            raise ValueError('B wait point must remain outside W + reserved margin')
        if not (115 < self.point[0] < 1165 and 115 < self.point[1] < 605):
            raise ValueError('B wait point too close to image boundary')

    def verify_safe_start(self):
        """Recheck the same physical interlocks on both start and resume."""
        status = read_status()
        if status.get('MAGNET') != 'OFF':
            raise RuntimeError('B PREPOSITION BLOCKED: magnet must be OFF')
        if not (status.get('LIFT_ANGLE') == '90' and
                status.get('LIFT_TARGET') == '90' and status.get('LIFT') == 'STOP'):
            raise RuntimeError('B PREPOSITION BLOCKED: lift must be HOME 90 / STOP')
        if robot_b_client.stop() is not True:
            raise RuntimeError('B initial STOP failed; CUT MOTOR POWER')

    def start(self):
        if self.state != 'IDLE':
            return
        if self.live:
            self.verify_safe_start()
        self.state = 'RUNNING' if self.live else 'PREVIEW'
        self.started = time.monotonic()
        self.write_event('B_PREPOSITION_START',
                         live=self.live, b_wait_point_px=list(self.point),
                         w=list(self.w), trigger=self.trigger)
        if not self.live:
            print('[S2] PREVIEW ONLY: B wheels will NOT move during A. Use --enable-preposition after dry inspection.')

    def pause(self, reason='A STAGE FINISHED'):
        """End camera ownership only after B STOP has been confirmed.

        PAUSED is *not* an arrival or a final PARTIAL result. A later process
        may resume using the original start time and accumulated step count.
        """
        if self.state != 'RUNNING':
            return
        try:
            self.checked_stop()
        except Exception as exc:
            self.state = 'FAULT'
            self.write_event('B_PREPOSITION_FAULT',
                             reason=f'PAUSE STOP UNCONFIRMED: {exc}',
                             steps=self.step_count)
            raise
        self.state = 'PAUSED'
        self.write_event('B_PREPOSITION_PAUSED', reason=reason,
                         steps=self.step_count,
                         elapsed_s=round(time.monotonic()-self.started, 3))

    def resume(self, *, original_start_t, completed_steps):
        """Resume from a verified stationary boundary, not a second START.

        monotonic timestamps are shared by subprocesses on the same PC.
        The original time and step budgets remain in force.
        """
        if not self.live or self.state != 'IDLE':
            raise RuntimeError('B resume requires a fresh LIVE controller')
        now = time.monotonic()
        start_t = float(original_start_t)
        steps = int(completed_steps)
        if (not math.isfinite(start_t) or start_t <= 0 or start_t > now
                or now - start_t >= self.max_seconds):
            raise RuntimeError('B resume denied: original time budget exhausted')
        if steps < 0 or steps >= self.max_steps:
            raise RuntimeError('B resume denied: original step budget exhausted')
        self.verify_safe_start()
        self.started = start_t
        self.step_count = steps
        self.state = 'RUNNING'
        self.write_event('B_PREPOSITION_RESUMED',
                         steps=self.step_count,
                         elapsed_s=round(now-start_t, 3))

    def checked_stop(self):
        if not self.live:
            return
        if robot_b_client.stop() is not True:
            raise RuntimeError('B PREPOSITION STOP FAILED - CUT MOTOR POWER')

    def stop(self, reason='STOP', *, error=False):
        if self.state in ('IDLE', 'FINISHED', 'FAULT', 'INCOMPLETE', 'PREVIEW_FINISHED'):
            return
        self.checked_stop()
        if error:
            self.state = 'FAULT'
            self.write_event('B_PREPOSITION_FAULT', reason=reason, steps=self.step_count)
        elif self.state == 'PREVIEW':
            self.state = 'PREVIEW_FINISHED'
            self.write_event('B_PREPOSITION_PREVIEW_DONE', reason=reason)
        elif self.state == 'ARRIVED':
            self.state = 'FINISHED'
            self.write_event('B_PREPOSITION_DONE',
                             steps=self.step_count, duration_s=round(time.monotonic()-self.started, 3))
        else:
            self.state = 'INCOMPLETE'
            self.write_event('B_PREPOSITION_PARTIAL', reason=reason,
                             steps=self.step_count, duration_s=round(time.monotonic()-self.started, 3))

    def wait_for_clear_path(self, reason, now):
        """Stop B, then wait without motion while A temporarily blocks B->P.

        This is allowed ONLY while A and B's current positions remain outside
        the existing conservative separation threshold. It does not relax
        any corridor or collision constraints, and the global time/step
        limits remain active.
        """
        first_wait = self.path_wait_reason != reason
        if first_wait or now - self.path_wait_last_stop >= 1.0:
            self.checked_stop()
            self.path_wait_last_stop = now
        if self.path_wait_reason is None:
            self.path_wait_since = now
        self.path_wait_reason = reason
        self.stable_count = 0
        if first_wait or now - self.path_wait_last_log >= 3.0:
            self.write_event('B_PREPOSITION_WAIT', reason=reason,
                             wait_s=round(now-self.path_wait_since, 2),
                             steps=self.step_count)
            self.path_wait_last_log = now

    def clear_path_wait(self, now):
        if self.path_wait_reason is not None:
            self.write_event('B_PREPOSITION_PATH_CLEAR',
                             previous_reason=self.path_wait_reason,
                             wait_s=round(now-self.path_wait_since, 2),
                             steps=self.step_count)
            self.path_wait_reason = None
            self.path_wait_since = 0.0

    def step(self, robots):
        if self.state == 'IDLE':
            self.start()
        if self.state in ('PREVIEW_FINISHED', 'FINISHED', 'FAULT', 'INCOMPLETE', 'PAUSED'):
            return
        now = time.monotonic()
        if now - self.started >= self.max_seconds or self.step_count >= self.max_steps:
            self.stop('PREPOSITION TIME/STEP LIMIT')
            return
        a_marker = robots.get(0)
        b_marker = robots.get(2)
        if a_marker is None or b_marker is None:
            if self.live and self.moved:
                self.checked_stop()
            # No blind navigation: if a marker is absent, nothing moves.
            if self.last_pose_time and now - self.last_pose_time > 1.0:
                self.stop('A/B MARKER LOST', error=self.live)
            elif not self.last_pose_time and now - self.started > 1.5:
                self.stop('A/B MARKER NOT FOUND', error=self.live)
            return
        self.last_pose_time = now
        b_xy = chassis_xy(b_marker, self.geometry)
        a_xy = chassis_xy(a_marker, self.a_geometry)
        if self.state == 'PREVIEW':
            if self.step_count == 0:
                self.write_event('B_PREPOSITION_PREVIEW', b_xy=[round(v, 1) for v in b_xy],
                                 a_xy=[round(v, 1) for v in a_xy],
                                 wait_point=list(self.point))
                self.step_count = 1
            return
        # Conservative safety: even the straight B-to-P corridor must stay clear
        # of W and of A's CURRENT position. This is NOT full obstacle avoidance.
        if (point_to_segment(self.w[:2], b_xy, self.point)
                <= self.w[2] + self.min_w_clearance):
            self.stop('B->P PATH INTERSECTS RESERVED W AREA', error=True)
            return
        if not (80 < b_xy[0] < 1200 and 80 < b_xy[1] < 640):
            self.stop('B CHASSIS TOO CLOSE TO IMAGE EDGE', error=True)
            return
        # Distinguish a temporarily occupied PLANNED corridor from current
        # robot-to-robot proximity. A genuinely close A/B pair remains a fault.
        if dist(a_xy, b_xy) <= self.min_ab_clearance:
            self.stop('A/B CURRENT SEPARATION BELOW SAFE THRESHOLD', error=True)
            return
        if point_to_segment(a_xy, b_xy, self.point) <= self.min_ab_clearance:
            self.wait_for_clear_path('A TOO CLOSE TO B->P CORRIDOR', now)
            return
        # Approximate reserved pushing corridor A(current)->W, not a motion plan.
        if (segment_separation(a_xy, self.w[:2], b_xy, self.point)
                <= self.a_route_clearance):
            self.wait_for_clear_path('B->P CORRIDOR TOO CLOSE TO A->W PUSH LANE', now)
            return
        self.clear_path_wait(now)
        current_dist = dist(b_xy, self.point)
        if current_dist <= self.arrival_px:
            self.stable_count += 1
            if self.stable_count >= 4:
                self.state = 'ARRIVED'
                self.stop('WAIT POINT REACHED')
            return
        self.stable_count = 0
        if self.last_point is not None and now - self.last_command_at >= self.cooldown_s:
            if self.last_action == 'ADVANCE':
                progress = dist(self.last_point, b_xy)
                stalled = progress < 0.6
            else:
                progress = abs(wrap_deg(float(b_marker['angle'])-self.last_heading))
                stalled = progress < 0.3
            self.no_progress = self.no_progress + 1 if stalled else 0
            if self.no_progress >= 9:
                self.stop('B NO MEASURED PROGRESS', error=True)
                return
        if now - self.last_command_at < self.cooldown_s:
            return
        heading = math.degrees(math.atan2(self.point[1] - b_xy[1],
                                          self.point[0] - b_xy[0]))
        heading_error = wrap_deg(heading - float(b_marker['angle']))
        if abs(heading_error) > self.heading_tolerance_deg:
            sign = 1 if heading_error > 0 else -1
            left = self.turn_pwm * sign
            right = -self.turn_pwm * sign
            pulse_s = self.turn_pulse_s
            label = 'TURN_RIGHT' if sign > 0 else 'TURN_LEFT'
        else:
            left = right = self.drive_pwm
            pulse_s = self.drive_pulse_s
            label = 'ADVANCE'
        self.last_point = b_xy
        self.last_heading = float(b_marker['angle'])
        self.last_action = label
        try:
            if robot_b_client.pulse(int(left), int(right), round(pulse_s*1000)) is not True:
                raise RuntimeError('B PREPOSITION PULSE FAILED / UNKNOWN; NO RETRY')
            self.moved = True
        finally:
            # HTTP transport failures are dangerous: do not claim STOP succeeded.
            self.checked_stop()
        self.last_command_at = time.monotonic()
        self.step_count += 1
        if self.step_count == 1 or self.step_count % 5 == 0:
            self.write_event('B_PREPOSITION_STEP', action=label,
                             distance_px=round(current_dist, 2),
                             heading_error_deg=round(heading_error, 1),
                             step=self.step_count)
