"""Stage 3.12.9: retain 3.12.8 safety; distinguish forward pushed blocks from rear obstacles.

Stage 3.12.4: Stage 3.12.2 plus supervised keyboard takeover and fresh replan.

Single T starts all reachable groups. After each verified reverse, retry fresh
vision and preparation-point planning while STOPPED. Hard faults still HOLD.
Run: python -m tasks.auto_push_circle_stage3129
"""
from __future__ import annotations

import math
import time
from pathlib import Path
import cv2
import numpy as np

from config import CAMERA_ID, FRAME_WIDTH, FRAME_HEIGHT, CAMERA_FPS, ROBOT_NAMES
from vision.camera import open_camera
from vision.aruco_detector import ArucoRobotDetector
from vision.block_detector import BlockDetector
from control.push_planner import w_zone, block_inside_circle
from tasks.auto_push_circle_one_stage3127 import OneGroupController
from tasks import push_task_circle as circle

base = circle.base

WINDOW = 'Stage 3.12.9 - TARGET RECOVERY + SIX VERIFIED REVERSE PULSES'
MIN_RED_AREA = 120
# Exhibition-only opt-in; imported experimental runners remain unchanged.
ENABLE_DYNAMIC_RESCAN = True
TARGET_RESCAN_INTERVAL_SEC = 1.0
TARGET_REPLAN_SHIFT_PX = 25.0
TARGET_REPLAN_MAX_ATTEMPTS = 5
LOCK_DISTANCE_PX = 110     # maximum centroid shift per observation
AMBIGUITY_MARGIN_PX = 25 # diagnostic only; permit nearest contour when red blocks split
MISSING_LIMIT_FRAMES = 3  # retained for compatibility; recovery is time-bounded below
# When a pushed red contour is briefly lost, STOP and reacquire before any motion.
# Do not expand the original 110px identity gate or assume that W-edge contact
# is a successful delivery.
TARGET_RECOVERY_WAIT_SEC = 2.0
TARGET_RECOVERY_STABLE_FRAMES = 3
TARGET_RECOVERY_STABLE_SHIFT_PX = 12.0
TARGET_RECOVERY_LANE_EXTRA_PX = 15.0
# Short ArUco dropouts: stop motors immediately, resume only on stable vision.
ARUCO_DROPOUT_TIMEOUT_SEC = 2.0
ARUCO_RESUME_STABLE_FRAMES = 3
# Explicitly opt in only after checking the Arduino watchdog and physical cutoff.
ENABLE_MOTOR_AUTOMATION = True

# Stage 3.8.3a - first test B (manual retreat).
# Switch to True only after B retreat succeeds in a clear area.
AUTO_RETREAT_AFTER_PUSH = True
# Stage 3.12.6: exit a verified distance, NOT the old preparation point.
# Camera-height dependent pixel values: tune against real robot size after testing.
RETREAT_TARGET_PX = 175  # legacy manual target; automatic exit is pulse-count based
AUTO_EXIT_PULSES = 6
AUTO_EXIT_MIN_PROGRESS_PX = 85  # reject failed/slipping reverse; not a safety-distance guarantee
RETREAT_COMPLETION_TOLERANCE_PX = 15
RETREAT_PREP_TOLERANCE_PX = 22  # retained for old manual-mode compatibility
RETREAT_PREP_MAX_LATERAL_PX = 55  # legacy only; no longer gates autonomous exit
RETREAT_MAX_RETURN_PX = 450  # legacy only
# Soft/hard preparation-point preference. Hard 60px rejects previous y=57 case;
# soft 100px prefers interior candidates without excluding nearer valid plans.
PREP_EDGE_HARD_PX = circle.CIRCLE_PREP_EDGE_HARD_PX
PREP_EDGE_PREFERRED_PX = circle.CIRCLE_PREP_EDGE_PREFERRED_PX
# Stop an exit that would move toward an edge when already near it.
RETREAT_EDGE_CAUTION_PX = 48
RETREAT_MAX_SECONDS = 40.0
RETREAT_PWM = 95
# Stage 3.12.5: mild closed-loop wheel trim on each verified reverse pulse.
# Positive yaw error uses a slightly faster-magnitude right wheel in reverse.
# Keep trim bounded; if yaw exceeds the existing 18 deg limit, HOLD.
RETREAT_STEERING_DEADBAND_DEG = 3.0
RETREAT_STEERING_KP = 0.9
RETREAT_STEERING_MAX_PWM = 12
RETREAT_PULSE_SEC = 0.15
RETREAT_SETTLE_SEC = 0.55
RETREAT_VISION_WAIT_SEC = 2.0
RETREAT_VISION_STABLE_FRAMES = 3
RETREAT_MAX_PULSES = 35
RETREAT_MAX_SINGLE_STEP_PX = 110
RETREAT_HEADING_LIMIT_DEG = 18
RETREAT_OBJECT_MARGIN_PX = 28
# Legacy manually requested retreat can ignore red-block proximity.
# Autonomous retreat ALWAYS checks red blocks in this version.
# Image edge, other robot, pose, angle, and command-stop checks stay enabled.
IGNORE_RED_BLOCKS_WHEN_RETREATING = True
RETREAT_OTHER_ROBOT_MARGIN_PX = 90

# Continuous mission supervision. Conservative completion checks.
SCAN_STABLE_FRAMES = 8
SCAN_TIMEOUT_SEC = 20.0
PLAN_RETRY_LOG_INTERVAL_SEC = 2.0
MIN_COMPLETION_OBSERVATIONS = 12
MAX_GROUPS_PER_RUN = 12

# Stage 3.12.2: completion is based on red pixels in the CURRENT push lane,
# not bounding rectangles/centroids of contours that may merge inside W.
COMPLETION_LANE_HALF_WIDTH_PX = 45   # tuned for arranged small red blocks
COMPLETION_OUTSIDE_MAX_PIXELS = 10
COMPLETION_INSIDE_GAIN_MIN_PIXELS = 80
COMPLETION_CONFIRM_FRAMES = 3
COMPLETION_REQUIRE_PUSH_STEPS = 2
COMPLETION_NEAR_W_EXTRA_PX = 125
# Strict full-in-circle red occupancy checks. Pixel thresholds tolerate tiny
# isolated detection artifacts, not a visible protruding piece of a block.
COMPLETION_INNER_MARGIN_PX = 8
FINAL_OUTSIDE_MAX_PIXELS = 10
FINAL_RED_OPEN_KERNEL = 3
# NAV safety gate: approximate chassis half-width + uncertainty, in image pixels.
# This STOPS on a blocked straight corridor; it does not invent a detour.
NAV_BLOCK_CLEARANCE_PX = 55
# Independent hard stop: robot's calibrated body center must not get too
# close to W center. This is a LIMIT (HOLD), never proof of success.
MIN_BODY_DISTANCE_TO_W_FACTOR = 0.55
MIN_BODY_DISTANCE_TO_W_PX = 65


def groups_from_mask(mask, zone):
    binary = np.uint8(mask > 0) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_RED_AREA:
            continue
        moment = cv2.moments(c)
        if moment['m00'] <= 0:
            continue
        box = cv2.boundingRect(c)
        center = (moment['m10'] / moment['m00'], moment['m01'] / moment['m00'])
        result.append({'contour': c, 'box': box, 'center': center,
                       'area': area, 'inside': bool(block_inside_circle({'box': box}, zone))})
    return result


def isolated_mask(shape, group):
    result = np.zeros(shape, dtype=np.uint8)
    if group is not None:
        cv2.drawContours(result, [group['contour']], -1, 255, thickness=cv2.FILLED)
    return result


def shortest_match(groups, anchor):
    if anchor is None:
        return None, 'NO LOCK ANCHOR'
    ordered = sorted(((math.dist(g['center'], anchor), g) for g in groups), key=lambda pair: pair[0])
    if not ordered or ordered[0][0] > LOCK_DISTANCE_PX:
        return None, 'LOCKED TARGET MISSING'
    if len(ordered) > 1 and ordered[1][0] - ordered[0][0] < AMBIGUITY_MARGIN_PX:
        # All red pieces are acceptable work items in this experiment.
        # Their contours can split/merge on contact. Keep the nearest
        # plausible contour instead of halting for an identity tie.
        # We STILL reject candidates > LOCK_DISTANCE_PX above.
        return ordered[0][1], 'MULTIPLE RED - NEAREST CONTINUED'
    return ordered[0][1], 'LOCKED TARGET'


def nav_corridor_clear(start, end, groups, padding=NAV_BLOCK_CLEARANCE_PX):
    """Conservative swept straight-line check against ALL red groups.

    Includes the selected target: reaching its PREP must not pass through it.
    A valid straight corridor is not proof that the base NAV controller will
    follow it exactly, so the check is repeated during navigation.
    """
    if start is None or end is None:
        return False, 'NAV PATH UNKNOWN'
    a = tuple(map(int, start))
    b = tuple(map(int, end))
    for group in groups:
        x, y, w, h = group['box']
        rect = (int(x-padding), int(y-padding),
                int(w+2*padding), int(h+2*padding))
        intersects, _, _ = cv2.clipLine(rect, a, b)
        if intersects:
            return False, (f'NAV PATH BLOCKED BY RED AT '
                           f'{group["center"][0]:.0f},{group["center"][1]:.0f}')
    return True, 'NAV CORRIDOR CLEAR'


def red_outside_safe_w_pixels(mask, zone):
    """Check all sufficiently coherent red pixels, including small contours.

    A contour smaller than MIN_RED_AREA must not silently count as completed.
    Treat the W boundary margin as NOT YET DELIVERED.
    """
    if mask is None:
        return 10**9
    binary = np.uint8(mask > 0) * 255
    kernel = np.ones((FINAL_RED_OPEN_KERNEL, FINAL_RED_OPEN_KERNEL), np.uint8)
    clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    h, w = clean.shape
    yy, xx = np.ogrid[:h, :w]
    cx, cy, r = zone
    safe_radius = max(0, r - COMPLETION_INNER_MARGIN_PX)
    outside = ((xx-cx)**2 + (yy-cy)**2) > safe_radius**2
    return int(np.count_nonzero((clean > 0) & outside))


def set_planning_context(task, groups):
    task.planning_groups = groups
    task.prep_validator = lambda start, end: nav_corridor_clear(start, end, groups)


def candidate_plan(robot, group, groups, task, width, height):
    """Same candidate selection as the lower task; includes ALL red groups."""
    set_planning_context(task, groups)
    if robot is None:
        return None, 'ROBOT NOT VISIBLE'
    return task.preview(robot, group['center'], [group['box']], width, height)


class PushLaneCompletion:
    """Monitor only the current push lane; tolerate merged contours in W.

    We require BOTH outside-W red clearance AND increased red occupancy inside
    W since target locking. A transient disappearance/occlusion alone is NOT
    accepted as successful delivery. An independent body-position limit HOLDs.
    """

    def __init__(self, zone):
        self.zone = zone
        self.origin = None
        self.direction = None
        self.lane_half_width = COMPLETION_LANE_HALF_WIDTH_PX
        self.reference_inside = None
        self.confirmed = 0
        self.last_print = 0.0
        self.precomputed_shape = None
        self.lane_mask = None
        self.outside_mask = None
        self.inside_mask = None

    def reset(self):
        self.origin = None
        self.direction = None
        self.reference_inside = None
        self.confirmed = 0
        self.precomputed_shape = None

    def set_target(self, group, heading, raw_mask):
        self.origin = tuple(group['center'])
        rad = math.radians(float(heading))
        self.direction = (math.cos(rad), math.sin(rad))
        self.lane_half_width = max(
            COMPLETION_LANE_HALF_WIDTH_PX,
            0.6 * max(group['box'][2], group['box'][3])
        )
        self._ensure_masks(raw_mask.shape)
        self.reference_inside = self._pixels(raw_mask, self.inside_mask)
        self.confirmed = 0
        print('MERGE GUARD INIT | INSIDE BASELINE:', self.reference_inside,
              '| LANE HALF WIDTH:', round(self.lane_half_width, 1))

    def _ensure_masks(self, shape):
        if self.precomputed_shape == shape:
            return
        h, w = shape
        yy, xx = np.ogrid[:h, :w]
        cx, cy, radius = self.zone
        dx = xx - self.origin[0]
        dy = yy - self.origin[1]
        ux, uy = self.direction
        along = dx * ux + dy * uy
        lateral = np.abs(-dx * uy + dy * ux)
        # Only the forward corridor of this task, not other waiting groups.
        lane = (along >= -24.0) & (lateral <= self.lane_half_width)
        inside_circle = ((xx-cx)**2 + (yy-cy)**2) <= max(0, radius-7)**2
        # Outside counting uses W's actual radius (small pixel edge tolerance).
        outside_circle = ((xx-cx)**2 + (yy-cy)**2) > max(0, radius-COMPLETION_INNER_MARGIN_PX)**2
        self.lane_mask = lane
        self.inside_mask = lane & inside_circle
        self.outside_mask = lane & outside_circle
        self.precomputed_shape = shape

    @staticmethod
    def _pixels(mask, roi):
        return int(np.count_nonzero((mask > 0) & roi))

    def evaluate(self, mask, robot, geometry, push_steps):
        if self.origin is None or robot is None or mask is None:
            self.confirmed = 0
            return 'WAIT', 'NO VALID CURRENT TARGET/POSE'
        self._ensure_masks(mask.shape)
        body = base.chassis_pose(robot, geometry)
        cx, cy, r = self.zone
        body_dist = math.hypot(body['x']-cx, body['y']-cy)
        outside = self._pixels(mask, self.outside_mask)
        inside = self._pixels(mask, self.inside_mask)
        gain = inside - self.reference_inside
        near = body_dist <= r + COMPLETION_NEAR_W_EXTRA_PX
        enough_steps = push_steps >= COMPLETION_REQUIRE_PUSH_STEPS
        # Do not turn a single masked/occluded frame into success.
        pixel_complete = (
            near and enough_steps
            and outside <= COMPLETION_OUTSIDE_MAX_PIXELS
            and gain >= COMPLETION_INSIDE_GAIN_MIN_PIXELS
        )
        self.confirmed = self.confirmed + 1 if pixel_complete else 0
        diagnostic = (f'outside={outside} inside_gain={gain} '
                      f'body_to_W={body_dist:.1f}px '
                      f'stable={self.confirmed}/{COMPLETION_CONFIRM_FRAMES}')
        if self.confirmed >= COMPLETION_CONFIRM_FRAMES:
            return 'COMPLETE', diagnostic
        # Do not silently push deep into a pile if visual identity is lost.
        if (enough_steps and body_dist <= max(MIN_BODY_DISTANCE_TO_W_PX,
                                              r * MIN_BODY_DISTANCE_TO_W_FACTOR)):
            return 'LIMIT', diagnostic
        return 'WAIT', diagnostic

class MultiGroupRunner:
    def __init__(self, geometry, zone, dynamic_rescan=False):
        self.controller = OneGroupController(geometry, zone)
        self.dynamic_rescan = dynamic_rescan
        self.replan_requested = None
        self.replan_count = 0
        self.replan_reference = None
        self.next_rescan = 0.0
        self.zone = zone
        self.status = 'IDLE - PRESS T FOR ONE GROUP'
        self.selected = None
        self.anchor = None
        self.missing_frames = 0
        self.completed = 0
        self.lock_active = False
        self.last_mode = 'IDLE'
        self.aruco_lost_since = None
        self.aruco_recovered_frames = 0
        self.merge_guard = PushLaneCompletion(zone)
        self.just_started_lane = False
        self.target_recovery_started = None
        self.target_recovery_stable = 0
        self.target_recovery_last_center = None

    def _request_dynamic_replan(self, reason):
        # Stop and discard the old target before allowing mission SCAN.
        self.stop('DYNAMIC REPLAN: ' + reason)
        if self.controller.mode != 'IDLE' or self.controller.task.state != 'IDLE':
            return
        if self.replan_count >= TARGET_REPLAN_MAX_ATTEMPTS:
            self.controller.hold('DYNAMIC REPLAN LIMIT - INSPECT')
            return
        self.replan_count += 1
        self.replan_requested = reason
        print(f'DYNAMIC REPLAN | {self.replan_count}/{TARGET_REPLAN_MAX_ATTEMPTS} | {reason}')

    def _check_dynamic_target(self, groups, now):
        if not self.dynamic_rescan or self.replan_reference is None:
            return False
        task = self.controller.task
        if self.controller.mode not in ('PLAN', 'NAV', 'ALIGN', 'RECOVERY', 'PUSH'):
            return False
        # Never replan automatically after a push pulse may have contacted a block.
        if task.push_steps != 0 or task.state in ('FAULT', 'PUSH_COMPLETE'):
            return False
        group, _ = shortest_match(groups, self.replan_reference)
        shift = (math.dist(group['center'], self.replan_reference)
                 if group is not None else float('inf'))
        # Immediate safety response before the next pulse, even between periodic checks.
        if group is None or group['inside'] or shift >= TARGET_REPLAN_SHIFT_PX:
            reason = ('TARGET MISSING / MOVED OUTSIDE LOCK' if group is None else
                      'TARGET NOW IN W' if group['inside'] else f'TARGET SHIFT {shift:.1f}px')
            self._request_dynamic_replan(reason)
            return True
        if now >= self.next_rescan:
            self.next_rescan = now + TARGET_RESCAN_INTERVAL_SEC
            print(f'DYNAMIC RESCAN | TARGET STABLE | SHIFT={shift:.1f}px')
        return False

    def _reset_target_recovery(self):
        self.target_recovery_started = None
        self.target_recovery_stable = 0
        self.target_recovery_last_center = None

    def _recovery_candidate_in_lane(self, group):
        """Reacquire only within the locked push corridor, not another red block."""
        guard = self.merge_guard
        if guard.origin is None or guard.direction is None:
            return False
        dx = group['center'][0] - guard.origin[0]
        dy = group['center'][1] - guard.origin[1]
        ux, uy = guard.direction
        along = dx * ux + dy * uy
        lateral = abs(-dx * uy + dy * ux)
        return (along >= -24.0 and
                lateral <= guard.lane_half_width + TARGET_RECOVERY_LANE_EXTRA_PX)

    def stop(self, reason='MANUAL STOP'):
        self.controller.stop(reason)
        self.replan_requested = None
        self.replan_reference = None
        self.selected = None
        self.anchor = None
        self.lock_active = False
        self.aruco_lost_since = None
        self.aruco_recovered_frames = 0
        self.merge_guard.reset()
        self.just_started_lane = False
        self._reset_target_recovery()
        self.status = reason

    def choose(self, groups, robot, width, height):
        cx, cy, _ = self.zone
        ranked = sorted((g for g in groups if not g['inside']),
                        key=lambda g: math.dist(g['center'], (cx, cy)))
        fallback = None
        for group in ranked:
            preview, why = candidate_plan(robot, group, groups, self.controller.task, width, height)
            if preview is None:
                continue
            if 'INTERIOR PREP' in why:
                return group, preview, 'SELECTED: ' + why
            if fallback is None:
                fallback = (group, preview, 'SELECTED: ' + why)
        if fallback is not None:
            return fallback
        reasons = []
        for group in ranked:
            _, why = candidate_plan(robot, group, groups, self.controller.task, width, height)
            reasons.append(why)
        details = ', '.join(sorted(set(reasons))) if reasons else 'NO OUTSIDE GROUPS'
        return None, None, 'NO VALID PREP: ' + details

    def start(self, groups, robot, width, height):
        if not ENABLE_MOTOR_AUTOMATION:
            self.status = 'MOTOR DISABLED - SET FLAG AFTER WATCHDOG TEST'
            print(self.status)
            return
        if self.controller.mode not in ('IDLE', 'FINISHED'):
            self.status = 'PRESS S AFTER HOLD/FAULT'
            print(self.status)
            return
        if self.controller.mode == 'FINISHED':
            self.controller.stop('READY FOR NEXT TARGET')
            if self.controller.mode == 'FAULT':
                self.status = 'STOP FAILED - CUT POWER'
                return
        group, preview, reason = self.choose(groups, robot, width, height)
        if group is None:
            self.status = reason
            print(reason)
            return
        self.anchor = group['center']
        self.replan_reference = tuple(group['center'])
        self.next_rescan = time.monotonic() + TARGET_RESCAN_INTERVAL_SEC
        self.selected = group
        self.lock_active = True
        self.missing_frames = 0
        self.aruco_lost_since = None
        self.aruco_recovered_frames = 0
        self.merge_guard.reset()
        self.just_started_lane = True
        self._reset_target_recovery()
        self.controller.start()
        if self.controller.mode != 'PLAN':
            self.lock_active = False
            self.status = 'START REJECTED'
            return
        self.status = 'TARGET LOCKED - ONE GROUP AUTO'
        print('LOCK TARGET:', tuple(round(x, 1) for x in self.anchor))
        print('PREP CANDIDATE |', reason)

    def tick(self, groups, robot, mask, width, height):
        if not self.lock_active:
            return
        # Do not feed a missing robot pose into the motion controller.
        # Unlike HOLD, this pause is recoverable without pressing S.
        now = time.monotonic()
        if robot is None:
            if self.aruco_lost_since is None:
                if not base.stop():
                    self.controller.hold('ARUCO DROPOUT - STOP COMMAND FAILED')
                    self.lock_active = False
                    self.status = 'STOP FAILED - CUT MOTOR POWER'
                    return
                self.aruco_lost_since = now
                self.aruco_recovered_frames = 0
                self.status = 'ARUCO DROPOUT - MOTORS STOPPED'
                print('ARUCO DROPOUT - STOP AND WAIT')
            else:
                self.aruco_recovered_frames = 0
                if now - self.aruco_lost_since > ARUCO_DROPOUT_TIMEOUT_SEC:
                    self.controller.hold('ARUCO TIMEOUT - INSPECT')
                    self.lock_active = False
                    self.status = 'TASK HOLD: ARUCO TIMEOUT - INSPECT'
                    print(self.status)
            return
        if self.aruco_lost_since is not None:
            if now - self.aruco_lost_since > ARUCO_DROPOUT_TIMEOUT_SEC:
                self.controller.hold('ARUCO TIMEOUT - INSPECT')
                self.lock_active = False
                self.status = 'TASK HOLD: ARUCO TIMEOUT - INSPECT'
                print(self.status)
                return
            self.aruco_recovered_frames += 1
            if self.aruco_recovered_frames < ARUCO_RESUME_STABLE_FRAMES:
                self.status = ('ARUCO RECOVERING - MOTORS STOPPED '
                               f'{self.aruco_recovered_frames}/{ARUCO_RESUME_STABLE_FRAMES}')
                return
            self.aruco_lost_since = None
            self.aruco_recovered_frames = 0
            print('ARUCO RESTORED - RESUME WITH FRESH POSE')
        task = self.controller.task
        set_planning_context(task, groups)
        if self._check_dynamic_target(groups, now):
            return
        # Stable per-target lane is captured only after the task accepted its
        # plan, using the full red mask (not an isolated/merged contour).
        if (self.just_started_lane and task.heading is not None and
                self.selected is not None):
            self.merge_guard.set_target(self.selected, task.heading, mask)
            self.just_started_lane = False

        # Completion/limit check happens BEFORE the controller can issue the
        # next push pulse. Only evaluate while the wheels are nominally stopped
        # between pulses; PUSH_PULSE may be a blocking drive command.
        if (self.controller.mode == 'PUSH'
                and task.state in ('PUSH_READY', 'POSE_READY')
                and self.merge_guard.origin is not None):
            decision, diag = self.merge_guard.evaluate(
                mask, robot, task.geometry, task.push_steps)
            if decision == 'COMPLETE':
                if not task.stop_checked():
                    self.controller.hold('MERGED RED COMPLETE - STOP FAILED')
                    self.lock_active = False
                    return
                task.state = 'PUSH_COMPLETE'
                task.message = 'PUSH COMPLETE - MERGED RED IN W'
                print('MERGED RED COMPLETE |', diag)
            elif decision == 'LIMIT':
                self.controller.hold('PUSH LIMIT - CANNOT VERIFY RED INSIDE W | ' + diag)
                self.lock_active = False
                self.status = 'PUSH LIMIT - INSPECT; DO NOT FORCE MORE PUSHES'
                return
            else:
                if time.monotonic() - self.merge_guard.last_print >= 2.0:
                    print('MERGE GUARD |', diag)
                    self.merge_guard.last_print = time.monotonic()
        # When pushing, original tracker is authoritative; it moves with the block.
        if task.tracked_red is not None:
            anchor = task.tracked_red
        elif task.locked_block is not None:
            anchor = task.locked_block
        else:
            anchor = self.anchor
        # If lane completion was verified, no matched contour is required:
        # it may have vanished into an already-delivered red pile inside W.
        if task.state == 'PUSH_COMPLETE' and self.controller.mode == 'PUSH':
            previous = self.controller.mode
            self.controller.tick(robot, np.zeros_like(mask), width, height)
            if self.controller.mode == 'FINISHED':
                self.completed += 1
                self.status = 'GROUP FINISHED - AUTO RETREAT NEXT'
                self.lock_active = False
                print(self.status)
            elif self.controller.mode in ('HOLD', 'FAULT'):
                self.lock_active = False
                self.status = 'TASK ' + self.controller.mode + ': ' + self.controller.message
            return
        group, reason = shortest_match(groups, anchor)
        # Only a PUSH with a known, locked corridor may recover. NAV/PLAN
        # retain their existing immediate HOLD for a missing target.
        if group is None and self.controller.mode == 'PUSH' and task.state != 'PUSH_COMPLETE':
            self.missing_frames += 1
            if self.target_recovery_started is None:
                # A pulse may have executed before the camera lost the contour.
                # Never repeat that pulse or advance the task while blind.
                if not task.stop_checked():
                    self.controller.hold('TARGET MISSING - STOP FAILED')
                    self.lock_active = False
                    return
                self.target_recovery_started = now
                self.target_recovery_stable = 0
                self.target_recovery_last_center = None
                print('TARGET LOST DURING PUSH - STOPPED; WAIT UP TO',
                      TARGET_RECOVERY_WAIT_SEC, 's FOR STABLE REACQUISITION')
            if now - self.target_recovery_started >= TARGET_RECOVERY_WAIT_SEC:
                self.controller.hold('LOCKED TARGET MISSING AFTER 2s - INSPECT')
                self.lock_active = False
                self.status = 'TARGET RECOVERY TIMEOUT - INSPECT / PRESS S'
                print('TARGET RECOVERY TIMEOUT - NO BLIND PUSH')
                return
            self.status = 'TARGET MISSING - MOTORS STOPPED; RE-SCANNING'
            return

        if self.target_recovery_started is not None:
            # Still no motion during recovery, including frames that show a
            # different red contour or an unstable / out-of-lane candidate.
            if now - self.target_recovery_started >= TARGET_RECOVERY_WAIT_SEC:
                self.controller.hold('TARGET REACQUISITION TIMEOUT - INSPECT')
                self.lock_active = False
                self.status = 'TARGET RECOVERY TIMEOUT - INSPECT / PRESS S'
                print('TARGET RECOVERY TIMEOUT - NO BLIND PUSH')
                return
            if group is None or not self._recovery_candidate_in_lane(group):
                self.target_recovery_stable = 0
                self.target_recovery_last_center = None
                self.status = 'TARGET RECOVERY - WAITING FOR IN-LANE CONTOUR'
                return
            if (self.target_recovery_last_center is not None and
                    math.dist(group['center'], self.target_recovery_last_center)
                    <= TARGET_RECOVERY_STABLE_SHIFT_PX):
                self.target_recovery_stable += 1
            else:
                self.target_recovery_stable = 1
            self.target_recovery_last_center = group['center']
            self.status = (f'TARGET RECOVERY - STABLE '
                           f'{self.target_recovery_stable}/{TARGET_RECOVERY_STABLE_FRAMES}')
            if self.target_recovery_stable < TARGET_RECOVERY_STABLE_FRAMES:
                return
            # A second confirmed STOP before handing control back to the
            # existing PUSH verification logic. No direct motor command here.
            if not task.stop_checked():
                self.controller.hold('TARGET RECOVERY - STOP FAILED')
                self.lock_active = False
                return
            print('TARGET RECOVERED - 3 STABLE IN-LANE FRAMES; RESUME VERIFICATION')
            self._reset_target_recovery()

        if group is None:
            # Outside PUSH: preserve the original conservative behaviour.
            self.missing_frames += 1
            if not task.stop_checked():
                self.controller.hold('TARGET MISSING - STOP FAILED')
                self.lock_active = False
                return
            self.controller.hold(reason)
            self.status = reason + ' - INSPECT / PRESS S'
            self.lock_active = False
            return
        self.missing_frames = 0
        self.selected = group
        self.anchor = group['center']
        if self.controller.mode == 'PLAN':
            preview, reason = candidate_plan(robot, group, groups, task, width, height)
            if preview is None:
                self.controller.hold(reason)
                self.status = reason
                self.lock_active = False
                return
        # Repeat the navigation gate before each controller tick: a red block
        # can move or appear after the original plan was accepted.
        if task.state == 'NAV' and robot is not None:
            prep = getattr(task, 'target', None)
            if prep is None:
                self.controller.hold('NAV PREP UNKNOWN - INSPECT')
                self.status = 'NAV PREP UNKNOWN - STOPPED'
                self.lock_active = False
                return
            body = base.chassis_pose(robot, task.geometry)
            clear, blocked_reason = nav_corridor_clear(
                (body['x'], body['y']), prep, groups)
            if not clear:
                self.controller.hold(blocked_reason)
                self.status = blocked_reason + ' - STOPPED; INSPECT'
                self.lock_active = False
                return
        filtered = isolated_mask(mask.shape, group)
        previous = self.controller.mode
        self.controller.tick(robot, filtered, width, height)
        current = self.controller.mode
        if previous == 'PLAN' and current == 'NAV':
            origin = getattr(self.controller, 'target_origin', None)
            if origin is not None:
                self.replan_reference = tuple(origin)
        if current == 'FINISHED' and previous != 'FINISHED':
            self.completed += 1
            self.status = 'GROUP FINISHED - AUTO RETREAT NEXT'
            self.lock_active = False
            print(self.status)
        elif current in ('HOLD', 'FAULT'):
            self.status = 'TASK ' + current + ': ' + self.controller.message
            self.lock_active = False
        else:
            self.status = 'LOCKED | ' + current + ' | ' + task.state



class VisualRetreat:
    """Camera-verified backward pulses. Never drives if vision/path uncertain."""

    def __init__(self, geometry):
        self.geometry = geometry
        self.state = 'IDLE'
        self.message = 'NO RETREAT REQUESTED'
        self.origin = None
        self.heading = None
        self.progress = 0.0
        self.pulses = 0
        self.previous_position = None
        self.settle_until = 0.0
        self.started = 0.0
        self.vision_wait_started = 0.0
        self.vision_stable_frames = 0
        self.resume_state = 'SETTLE'
        self.target_progress = RETREAT_TARGET_PX
        self.prep_point = None
        self.exit_pulses = None

    def stop_checked(self):
        if not base.stop():
            self.state = 'FAULT'
            self.message = 'STOP FAILED - CUT MOTOR POWER'
            print(self.message)
            return False
        return True

    def cancel(self):
        if self.state == 'FAULT':
            self.stop_checked()
            print('RETREAT FAULT LOCKED - RESTART REQUIRED')
            return
        if self.stop_checked():
            self.state = 'IDLE'
            self.message = 'RETREAT CANCELLED'
            print(self.message)

    @staticmethod
    def dist_to_box(point, box):
        x, y, w, h = box
        cx = min(max(point[0], x), x + w)
        cy = min(max(point[1], y), y + h)
        return math.dist(point, (cx, cy))

    def clear_behind(self, position, heading, groups, robots, width, height):
        angle = math.radians(heading)
        backwards = (-math.cos(angle), -math.sin(angle))
        # When already near the edge, do not reverse farther out of the image.
        current_edge = min(position[0], width-position[0], position[1], height-position[1])
        future = (position[0] + backwards[0]*55, position[1] + backwards[1]*55)
        future_edge = min(future[0], width-future[0], future[1], height-future[1])
        if (future_edge < RETREAT_EDGE_CAUTION_PX and future_edge < current_edge):
            return False, 'REVERSE TOWARD CAMERA EDGE - INSPECT'
        # Sample the chassis centre along its prospective reverse path,
        # checking farther than one commanded pulse.
        # Auto exit must also avoid red blocks. The legacy ignore flag applies
        # only to an explicitly requested manual retreat.
        for distance in range(0, 121, 10):
            pt = (position[0] + backwards[0] * distance,
                  position[1] + backwards[1] * distance)
            # Camera-frame edges are not physical table boundaries.
            # ArUco visibility loss still stops the robot immediately.
            if self.exit_pulses is not None or not IGNORE_RED_BLOCKS_WHEN_RETREATING:
                red_margin = (max(RETREAT_OBJECT_MARGIN_PX, NAV_BLOCK_CLEARANCE_PX)
                              if self.exit_pulses is not None else RETREAT_OBJECT_MARGIN_PX)
                for g in groups:
                    # A just-pushed block is usually immediately IN FRONT of
                    # the chassis. The old d=0 corridor sample counted such a
                    # block as a *rear* obstacle merely because its box was
                    # within the broad 55 px clearance margin. A straight
                    # reverse moves AWAY from a block whose ENTIRE box is
                    # strictly ahead of the chassis centre.
                    # Do not exempt side-straddling or rear obstacles.
                    x, y, bw, bh = g['box']
                    forward_x, forward_y = -backwards[0], -backwards[1]
                    frontmost_rear_edge = min(
                        (corner_x - position[0]) * forward_x
                        + (corner_y - position[1]) * forward_y
                        for corner_x in (x, x + bw)
                        for corner_y in (y, y + bh)
                    )
                    if frontmost_rear_edge > 8.0:
                        continue
                    if self.dist_to_box(pt, g['box']) < red_margin:
                        return False, (f'RED BLOCK IN REAR CORRIDOR '
                                       f'| box={g["box"]} | at={distance}px '
                                       f'| min_forward={frontmost_rear_edge:.1f}px')
            for rid, r in robots.items():
                if rid == 0 or r is None:
                    continue
                other = base.chassis_pose(r, self.geometry)
                if math.dist(pt, (other['x'], other['y'])) < RETREAT_OTHER_ROBOT_MARGIN_PX:
                    return False, 'OTHER ROBOT IN REAR CORRIDOR'
        return True, 'REAR PATH CLEAR'

    def request(self, robot, groups, robots, width, height, prep_point=None):
        if self.state != 'IDLE':
            print('RETREAT NOT IDLE:', self.state)
            return False
        if robot is None:
            self.message = 'CANNOT RETREAT - ARUCO MISSING'
            print(self.message)
            return False
        body = base.chassis_pose(robot, self.geometry)
        pos = (body['x'], body['y'])
        # Exit strategy: move backward along the current heading for a bounded
        # distance. Do NOT reject merely because the old PREP is sideways.
        # Retain the old PREP only as a diagnostic landmark.
        self.target_progress = RETREAT_TARGET_PX  # informational; exit uses pulse count
        self.exit_pulses = AUTO_EXIT_PULSES if prep_point is not None else None
        self.prep_point = tuple(prep_point) if prep_point is not None else None
        ok, why = self.clear_behind(pos, body['angle'], groups, robots, width, height)
        if not ok:
            self.message = why
            print('RETREAT DENIED:', why)
            return False
        if not self.stop_checked():
            return False
        self.origin = pos
        self.heading = body['angle']
        self.previous_position = pos
        self.pulses = 0
        self.progress = 0.0
        self.started = time.monotonic()
        self.state = 'RUN'
        self.vision_stable_frames = 0
        self.message = 'SAFE-DISTANCE EXIT START'
        print('AUTO EXIT START | VERIFIED REVERSE PULSES:', self.exit_pulses, '| PREP NOT REQUIRED:', self.prep_point)
        return True

    def hold(self, why):
        if self.state == 'FAULT':
            self.stop_checked()
            return
        if not self.stop_checked():
            return
        self.state = 'HOLD'
        self.message = why
        print('RETREAT HOLD:', why)

    def tick(self, robot, groups, robots, width, height):
        if self.state not in ('RUN', 'SETTLE', 'WAIT_VISION'):
            return

        now = time.monotonic()
        if robot is None:
            if self.state != 'WAIT_VISION':
                # Stop immediately. Wait only while stopped.
                previous = self.state
                if not self.stop_checked():
                    return
                self.resume_state = previous
                self.vision_wait_started = now
                self.vision_stable_frames = 0
                self.state = 'WAIT_VISION'
                self.message = 'WAITING FOR ARUCO (MOTORS STOPPED)'
                print('RETREAT VISION LOST - STOP AND WAIT')
            elif now - self.vision_wait_started > RETREAT_VISION_WAIT_SEC:
                self.hold('ARUCO TIMEOUT - INSPECT')
            else:
                self.vision_stable_frames = 0
            return

        if self.state == 'WAIT_VISION':
            if now - self.vision_wait_started > RETREAT_VISION_WAIT_SEC:
                self.hold('ARUCO TIMEOUT - INSPECT')
                return
            self.vision_stable_frames += 1
            if self.vision_stable_frames < RETREAT_VISION_STABLE_FRAMES:
                return
            # A stationary observation is mandatory after re-detection.
            # Do NOT issue another reverse pulse on this frame.
            self.state = self.resume_state
            if self.state == 'SETTLE':
                self.settle_until = now + RETREAT_SETTLE_SEC
            self.message = 'ARUCO RECOVERED - VERIFYING MOTION'
            print('RETREAT VISION RECOVERED - VERIFY BEFORE NEXT PULSE')
            return

        body = base.chassis_pose(robot, self.geometry)
        pos = (body['x'], body['y'])
        error = (self.heading - body['angle'] + 180) % 360 - 180
        if abs(error) > RETREAT_HEADING_LIMIT_DEG:
            self.hold('RETREAT HEADING DRIFT')
            return
        angle = math.radians(self.heading)
        backward = (-math.cos(angle), -math.sin(angle))
        offset = (pos[0] - self.origin[0], pos[1] - self.origin[1])
        self.progress = offset[0] * backward[0] + offset[1] * backward[1]
        if self.progress < -12:
            self.hold('RETREAT MOVED WRONG WAY')
            return
        if self.state == 'SETTLE':
            if time.monotonic() < self.settle_until:
                return
            step = math.dist(pos, self.previous_position)
            print(f'RETREAT VERIFY | STEP={step:.1f}px | TOTAL={self.progress:.1f}px')
            if step > RETREAT_MAX_SINGLE_STEP_PX:
                self.hold('UNEXPECTED RETREAT STEP - INSPECT')
                return
            if step < 6:
                self.hold('NO BACKWARD MOTION - INSPECT')
                return
            self.state = 'RUN'
            return  # next camera observation before further motion
        if now - self.started > RETREAT_MAX_SECONDS:
            self.hold('RETREAT TIME LIMIT - INSPECT')
            return
        # Configured pulse count, each followed by settle/visual displacement
        # verification. Never silently declare success if reverse travel was tiny.
        if self.exit_pulses is not None and self.pulses >= self.exit_pulses:
            if self.progress < AUTO_EXIT_MIN_PROGRESS_PX:
                self.hold(f'AUTO EXIT TOO SHORT ({self.progress:.1f}px) - INSPECT')
                return
            if not self.stop_checked():
                return
            self.state = 'DONE'
            self.message = f'AUTO EXIT DONE - {self.exit_pulses} VERIFIED PULSES'
            print(f'AUTO EXIT DONE | {self.pulses}/{self.exit_pulses} pulses '
                  f'| reverse progress={self.progress:.1f}px')
            return
        if self.exit_pulses is None and self.progress >= max(0.0, self.target_progress - RETREAT_COMPLETION_TOLERANCE_PX):
            if not self.stop_checked():
                return
            self.state = 'DONE'
            self.message = 'SAFE-DISTANCE EXIT DONE - AUTO REPLAN STARTING'
            print(self.message)
            return
        if self.pulses >= RETREAT_MAX_PULSES:
            self.hold('RETREAT PULSE LIMIT - INSPECT')
            return
        # Do not try to reroute automatically when any obstacle is detected.
        ok, why = self.clear_behind(pos, body['angle'], groups, robots, width, height)
        if not ok:
            self.hold(why)
            return
        self.previous_position = pos
        self.pulses += 1
        # Use current ArUco heading to compensate moderate drift.
        # Differential yaw convention matches NAV ALIGN RIGHT: L > R => rightward yaw.
        # For reverse, L=(-PWM+trim), R=(-PWM-trim) produces that yaw.
        trim = 0
        if abs(error) > RETREAT_STEERING_DEADBAND_DEG:
            trim = int(round(max(-RETREAT_STEERING_MAX_PWM,
                                 min(RETREAT_STEERING_MAX_PWM,
                                     RETREAT_STEERING_KP * error))))
        left = -RETREAT_PWM + trim
        right = -RETREAT_PWM - trim
        print(f'RETREAT STEERING | heading_error={error:+.1f}deg '
              f'| trim={trim:+d} | L={left} R={right}')
        if not base.execute_local_pulse(left, right, RETREAT_PULSE_SEC):
            stopped = self.stop_checked()
            self.state = 'FAULT'
            self.message = ('REVERSE PULSE FAILED / OUTCOME UNKNOWN - RESTART REQUIRED'
                            if stopped else 'STOP FAILED - CUT MOTOR POWER')
            print(self.message)
            return
        self.settle_until = time.monotonic() + RETREAT_SETTLE_SEC
        self.state = 'SETTLE'
        print('RETREAT PULSE', self.pulses)


class AutonomousMission:
    """One T: push -> verified retreat -> fresh scan -> next target.

    Never clears HOLD/FAULT or overrides the existing motion safeguards.
    """

    def __init__(self):
        self.state = 'IDLE'
        self.message = 'PRESS T TO START'
        self.scan_started = 0.0
        self.stable = 0
        self.empty_observations = 0
        self.last_centers = None
        self.pending_completed = 0
        self.last_plan_retry_log = 0.0
        self.last_plan_reason = None
        self._last_logged_plan_reason = None

    def begin(self, runner, retreat):
        if self.state not in ('IDLE', 'COMPLETE'):
            print('MISSION ALREADY ACTIVE OR HELD:', self.state)
            return
        if runner.controller.mode in ('HOLD', 'FAULT') or retreat.state in ('HOLD', 'FAULT'):
            reason = (
                f'CONTROLLER={runner.controller.mode}: '
                f'{runner.controller.message} | '
                f'RETREAT={retreat.state}: '
                f'{retreat.message}'
            )
            print('MISSION FAULT DETAIL |', reason)
            self.abort(reason)
            return
        if runner.lock_active or retreat.state != 'IDLE':
            print('MISSION DENIED - ROBOT BUSY')
            return
        self.state = 'SCAN'
        self.scan_started = time.monotonic()
        self.stable = 0
        self.empty_observations = 0
        self.last_centers = None
        self.pending_completed = runner.completed
        self.last_plan_retry_log = 0.0
        self.last_plan_reason = None
        self._last_logged_plan_reason = None
        self.message = 'WAITING FOR STABLE SCAN'
        runner.replan_count = 0
        runner.replan_requested = None
        print('AUTONOMOUS MISSION STARTED')

    def abort(self, reason):
        self.state = 'HOLD'
        self.message = reason
        print('MISSION HOLD:', reason)

    def reset(self):
        self.state = 'IDLE'
        self.message = 'STOPPED - PRESS T TO START'
        self.stable = 0
        self.last_centers = None
        self.last_plan_retry_log = 0.0
        self.last_plan_reason = None
        self._last_logged_plan_reason = None

    def tick(self, runner, retreat, groups, robot, robots, width, height, mask):
        if self.state not in ('SCAN', 'WORK', 'RETREAT'):
            return
        if runner.controller.mode in ('HOLD', 'FAULT') or retreat.state in ('HOLD', 'FAULT'):
            self.abort('CONTROLLER/RETREAT FAULT - MANUAL INSPECTION')
            return
        if self.state == 'WORK':
            if runner.replan_requested is not None:
                reason = runner.replan_requested
                runner.replan_requested = None
                if runner.controller.mode != 'IDLE' or retreat.state != 'IDLE':
                    self.abort('DYNAMIC REPLAN DENIED - INSPECT')
                    return
                self.state = 'SCAN'
                self.scan_started = time.monotonic()
                self.stable = 0
                self.empty_observations = 0
                self.last_centers = None
                self.last_plan_retry_log = 0.0
                self.last_plan_reason = None
                self._last_logged_plan_reason = None
                self.message = 'DYNAMIC REPLAN - WAITING FOR STABLE SCAN'
                print('AUTO REPLAN: FRESH SCAN |', reason)
                return  # never reuse the frame which triggered STOP
            if runner.completed > self.pending_completed:
                self.pending_completed = runner.completed
                if runner.completed >= MAX_GROUPS_PER_RUN:
                    self.abort('MAX GROUP COUNT - INSPECT')
                    return
                if retreat.state != 'IDLE':
                    self.abort('RETREAT NOT READY')
                    return
                # Previous PREP is optional metadata; autonomous retreat is
                # now a bounded exit, never a forced return to an old point.
                prep_point = getattr(runner.controller.task, 'target', None)
                if not retreat.request(robot, groups, robots, width, height,
                                       prep_point=prep_point):
                    self.abort('AUTO RETREAT DENIED: ' + retreat.message)
                    return
                self.state = 'RETREAT'
                self.message = 'PUSH COMPLETE - AUTO RETREAT'
                return
            if not runner.lock_active:
                self.abort('TARGET LOST OR PUSH STOPPED - INSPECT')
            return
        if self.state == 'RETREAT':
            if retreat.state != 'DONE':
                if retreat.state not in ('RUN', 'SETTLE', 'WAIT_VISION'):
                    self.abort('RETREAT INTERRUPTED')
                return
            # DONE means a camera-verified reverse and a confirmed STOP.
            runner.stop('AUTO RESET AFTER VERIFIED RETREAT')
            if runner.controller.mode == 'FAULT':
                self.abort('RESET STOP FAILED - CUT POWER')
                return
            retreat.state = 'IDLE'
            self.state = 'SCAN'
            self.scan_started = time.monotonic()
            self.stable = 0
            self.empty_observations = 0
            self.last_centers = None
            self.message = 'RE-SCANNING AFTER RETREAT'
            self.last_plan_retry_log = 0.0
            self.last_plan_reason = None
            self._last_logged_plan_reason = None
            print('AUTO REPLAN: FRESH SCAN')
            return
        # SCAN: remain STOPPED until a fresh stable observation produces a
        # valid prep. A transient invalid preview is not a hardware fault.
        # Never advance a robot without a valid plan.
        if time.monotonic() - self.scan_started > SCAN_TIMEOUT_SEC:
            detail = self.last_plan_reason or 'NO STABLE VALID SCAN'
            if not runner.controller.task.stop_checked():
                self.abort('SCAN STOP FAILED - CUT MOTOR POWER')
            else:
                self.abort('SCAN TIMEOUT - ' + detail + ' - INSPECT')
            return
        if robot is None:
            self.stable = 0
            self.empty_observations = 0
            self.last_centers = None
            return
        outside = [g for g in groups if not g['inside']]
        centers = sorted((tuple(g['center']) for g in outside))
        if not centers:
            # Also check the RAW red mask: small protruding fragments can be
            # below the contour MIN_RED_AREA cutoff, yet still lie outside W.
            outside_pixels = red_outside_safe_w_pixels(mask, runner.zone)
            if outside_pixels > FINAL_OUTSIDE_MAX_PIXELS:
                self.empty_observations = 0
                self.stable = 0
                self.last_centers = None
                self.last_plan_reason = f'{outside_pixels} RED PIXELS OUTSIDE SAFE W'
                self.message = 'PARTIAL RED OUTSIDE W - STOPPED; INSPECT'
                if time.monotonic() - self.last_plan_retry_log >= PLAN_RETRY_LOG_INTERVAL_SEC:
                    print('FINAL W CHECK BLOCKED |', self.last_plan_reason)
                    self.last_plan_retry_log = time.monotonic()
                if not runner.controller.task.stop_checked():
                    self.abort('FINAL RED CHECK STOP FAILED - CUT POWER')
                return
            # Do not call ALL COMPLETE on one blank camera frame.
            self.empty_observations += 1
            self.stable = 0
            self.last_centers = None
            if self.empty_observations >= MIN_COMPLETION_OBSERVATIONS:
                if not runner.controller.task.stop_checked():
                    self.abort('FINAL STOP FAILED - CUT POWER')
                    return
                self.state = 'COMPLETE'
                self.message = 'SAFE W PIXEL CHECK PASSED - VERIFY PHYSICALLY'
                print('MISSION COMPLETE: NO SIGNIFICANT RED OUTSIDE SAFE W (VISUAL CHECK STILL REQUIRED)')
            return
        self.empty_observations = 0
        if (self.last_centers is not None and len(centers) == len(self.last_centers)
                and all(math.dist(a, b) <= 12 for a, b in zip(centers, self.last_centers))):
            self.stable += 1
        else:
            self.stable = 1
        self.last_centers = centers
        if self.stable < SCAN_STABLE_FRAMES:
            return
        selected, preview, why = runner.choose(groups, robot, width, height)
        if selected is None:
            # Stay stopped; retry a fresh scan instead of entering HOLD from
            # one unstable frame or one temporarily invalid preparation point.
            # Do not command motion until the original planner approves it.
            if not runner.controller.task.stop_checked():
                self.abort('PLAN RETRY STOP FAILED - CUT MOTOR POWER')
                return
            now = time.monotonic()
            self.last_plan_reason = why
            self.message = 'WAITING FOR VALID PREP - RETRYING SCAN'
            if (why != getattr(self, '_last_logged_plan_reason', None)
                    or now - self.last_plan_retry_log >= PLAN_RETRY_LOG_INTERVAL_SEC):
                elapsed = now - self.scan_started
                print(f'AUTO PLAN RETRY | {elapsed:.1f}/{SCAN_TIMEOUT_SEC:.0f}s | {why}')
                self.last_plan_retry_log = now
                self._last_logged_plan_reason = why
            self.stable = 0
            self.last_centers = None
            return
        runner.start(groups, robot, width, height)
        if not runner.lock_active:
            self.abort('NEXT TARGET START REJECTED')
            return
        self.pending_completed = runner.completed
        self.state = 'WORK'
        self.message = 'AUTO PUSHING GROUP ' + str(runner.completed + 1)
        print('AUTO NEXT GROUP:', runner.completed + 1)



# Stage 3.12.4: Operator-supervised, pulse-only manual control.
# Key events from cv2.waitKey are NOT a reliable key-release signal.
# Each key press therefore commands one short pulse followed by a verified STOP.
MANUAL_PWM = 90
MANUAL_TURN_PWM = 85
MANUAL_PULSE_SEC = 0.10
MANUAL_SETTLE_SEC = 0.40
MANUAL_STABLE_ARUCO_FRAMES = 3


class ManualTakeover:
    def __init__(self):
        self.active = False
        self.fault = False
        self.stable_frames = 0
        self.message = 'INACTIVE'
        self.was_visible = False
        self.ready_after = 0.0

    def _stop_checked(self):
        if not base.stop():
            self.active = False
            self.fault = True
            self.message = 'STOP FAILED - CUT MOTOR POWER AND RESTART'
            print('MANUAL FAULT:', self.message)
            return False
        return True

    def engage(self, runner, retreat, mission):
        if self.fault:
            print('MANUAL DENIED: STOP/COMM FAULT - CUT MOTOR POWER AND RESTART')
            return
        if self.active:
            print('MANUAL ALREADY ACTIVE')
            return
        if not ENABLE_MOTOR_AUTOMATION:
            print('MANUAL DENIED: MOTOR AUTOMATION DISABLED')
            return
        if runner.controller.mode == 'FAULT' or retreat.state == 'FAULT':
            print('MANUAL DENIED: HARD FAULT - CUT MOTOR POWER AND INSPECT')
            return
        # Never override a failed stop or allow old automation to remain armed.
        if not self._stop_checked():
            return
        retreat.cancel()
        if retreat.state == 'FAULT':
            self.fault = True
            print('MANUAL DENIED: RETREAT STOP FAILED')
            return
        runner.stop('MANUAL TAKEOVER - AUTO CANCELLED')
        if runner.controller.mode == 'FAULT':
            self.fault = True
            print('MANUAL DENIED: CONTROLLER STOP FAILED')
            return
        mission.reset()
        if not self._stop_checked():
            return
        self.active = True
        self.stable_frames = 0
        self.was_visible = False
        self.message = 'WAIT FOR STABLE ARUCO (3 FRAMES)'
        print('MANUAL ACTIVE | W/A/S/D = SHORT PULSE | SPACE = STOP | R = FRESH AUTO SCAN')
        print('CAUTION: MANUAL MODE DOES NOT AUTOMATICALLY AVOID OBSTACLES')

    def observe(self, robot):
        if not self.active:
            return
        if robot is None:
            self.stable_frames = 0
            if self.was_visible:
                if not self._stop_checked():
                    return
                print('MANUAL ARUCO LOST - STOPPED; WAIT FOR STABLE POSE')
            self.was_visible = False
            self.message = 'ARUCO MISSING - MOTION DISABLED'
            return
        self.was_visible = True
        if time.monotonic() < self.ready_after:
            self.stable_frames = 0
            self.message = 'SETTLING - WAIT FOR FRESH POSE'
            return
        self.stable_frames = min(MANUAL_STABLE_ARUCO_FRAMES, self.stable_frames + 1)
        if self.stable_frames < MANUAL_STABLE_ARUCO_FRAMES:
            self.message = f'WAIT FOR ARUCO {self.stable_frames}/{MANUAL_STABLE_ARUCO_FRAMES}'
        else:
            self.message = 'READY - SHORT PULSES ONLY'

    def pulse(self, key):
        if not self.active or self.fault:
            return
        if self.stable_frames < MANUAL_STABLE_ARUCO_FRAMES:
            print('MANUAL MOTION DENIED: ARUCO NOT STABLE')
            return
        commands = {
            ord('w'): (MANUAL_PWM, MANUAL_PWM),
            ord('s'): (-MANUAL_PWM, -MANUAL_PWM),
            ord('a'): (-MANUAL_TURN_PWM, MANUAL_TURN_PWM),
            ord('d'): (MANUAL_TURN_PWM, -MANUAL_TURN_PWM),
        }
        speeds = commands.get(key)
        if speeds is None:
            return
        if not base.execute_local_pulse(*speeds, MANUAL_PULSE_SEC):
            print('MANUAL PULSE FAILED / OUTCOME UNKNOWN')
            stopped = self._stop_checked()
            self.active = False
            self.fault = True
            self.message = ('PULSE FAILED - RESTART REQUIRED' if stopped
                            else 'STOP FAILED - CUT MOTOR POWER')
            return
        self.stable_frames = 0
        self.ready_after = time.monotonic() + MANUAL_SETTLE_SEC
        self.message = 'SETTLING - WAIT FOR FRESH POSE'

    def stop(self):
        if self.fault:
            print('MANUAL FAULT: CUT MOTOR POWER')
            return
        if self._stop_checked():
            self.message = 'STOPPED - PRESS R TO RESCAN OR WASD TO MOVE'
            print('MANUAL STOP CONFIRMED')

    def resume(self, runner, retreat, mission):
        if not self.active or self.fault:
            print('R DENIED: MANUAL MODE NOT READY')
            return
        if self.stable_frames < MANUAL_STABLE_ARUCO_FRAMES:
            print('R DENIED: WAIT FOR STABLE ARUCO')
            return
        if not self._stop_checked():
            return
        # Discard the old target, preparation point, and retreat trajectory.
        retreat.cancel()
        if retreat.state == 'FAULT':
            self.fault = True
            self.active = False
            return
        runner.stop('MANUAL FINISHED - RESET OLD PLAN')
        if runner.controller.mode == 'FAULT':
            self.fault = True
            self.active = False
            return
        mission.reset()
        if not self._stop_checked():
            return
        self.active = False
        self.message = 'AUTO RESCAN REQUESTED'
        mission.begin(runner, retreat)
        print('MANUAL EXIT - FRESH STABLE SCAN / AUTO REPLAN; NO OLD PATH RESUMED')



def adapt_home_markers(markers):
    """Use live home-style corners, preserving the existing A pose convention."""
    robots = {}
    for rid, corners in markers.items():
        if rid not in ROBOT_NAMES:
            continue
        p = np.asarray(corners, dtype=float).reshape(4, 2)
        center = p.mean(axis=0)
        direction = (p[0] + p[1]) / 2 - center
        if not np.isfinite(p).all() or np.linalg.norm(direction) < 1e-6:
            continue
        angle = math.degrees(math.atan2(direction[1], direction[0]))
        robots[rid] = {'name': ROBOT_NAMES[rid], 'x': int(center[0]),
                       'y': int(center[1]), 'angle': round(angle, 1)}
    return robots


def vision_diagnostic(camera, raw, markers, label):
    """Best effort only; call after STOP handling, never supply a control pose."""
    try:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
        print(f'A VISION {label} | IDs={sorted(markers)} | '
              f'focus={camera.get(cv2.CAP_PROP_FOCUS)} | '
              f'autofocus={camera.get(cv2.CAP_PROP_AUTOFOCUS)} | '
              f'frame_sharpness={sharp:.1f}', flush=True)
        folder = Path(__file__).resolve().parents[1] / 'data' / 'a_vision_debug'
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (str(time.time_ns()) + '_' + label + '.png')
        if cv2.imwrite(str(path), raw):
            print('A VISION RAW SAVED:', path, flush=True)
    except Exception as exc:
        print('A VISION DIAGNOSTIC FAILED:', exc, flush=True)


def main():
    # Same shared helper as AB HOME; no changes to the B module or camera driver.
    from test_b_full_auto_handoff_v4_4_drop_optimized import detect_shared_markers
    if (CAMERA_ID, FRAME_WIDTH, FRAME_HEIGHT, CAMERA_FPS) != (1, 1280, 720, 30):
        raise RuntimeError('A camera config differs from AB HOME; inspect config before motion')
    camera = open_camera(1, 1280, 720, 30)
    detector = ArucoRobotDetector(ROBOT_NAMES)
    block_detector = BlockDetector()
    runner = None
    retreat = None
    mission = AutonomousMission()
    manual = ManualTakeover()
    was_visible = False
    missing_reported = False
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        ok, first = camera.read()
        if not ok or first is None or first.shape[:2] != (720, 1280):
            raise RuntimeError('CAMERA READ FAILED OR RESOLUTION CHANGED')
        height, width = first.shape[:2]
        zone = w_zone(width, height)
        geometry = base.load_geometry(width, height)
        runner = MultiGroupRunner(geometry, zone, dynamic_rescan=ENABLE_DYNAMIC_RESCAN)
        retreat = VisualRetreat(geometry)
        if ENABLE_MOTOR_AUTOMATION and not runner.controller.task.stop_checked():
            raise RuntimeError('INITIAL STOP FAILED - CUT POWER')
        print('A VISION HOME-SHARED | RAW 1280x720 | FOCUS UNCHANGED | NO CACHED POSE', flush=True)
        print('=== STAGE 3.12.9 - MOTION V2 / SIX VERIFIED EXIT PULSES + NAV SAFETY GATE ===')
        print('LOCAL PULSE ms | NAV:', round(base.NAV_DRIVE_PULSE*1000), '| TURN:', round(base.TURN_PULSE*1000), '| FINE:', round(base.FINE_TURN_PULSE*1000), '| PUSH:', round(base.PUSH_PULSE_SEC*1000), '| RETREAT:', round(RETREAT_PULSE_SEC*1000))
        print('DYNAMIC RESCAN:', ENABLE_DYNAMIC_RESCAN, '| interval:', TARGET_RESCAN_INTERVAL_SEC, 's | shift:', TARGET_REPLAN_SHIFT_PX, 'px | max:', TARGET_REPLAN_MAX_ATTEMPTS)
        print('PHYSICAL POWER CUTOFF REQUIRED; KEYBOARD STOP WAITS FOR HTTP RETURN')
        print('T = AUTO START | M = MANUAL TAKEOVER | Q = QUIT')
        print('MANUAL: W/A/S/D = SHORT PULSE | SPACE = STOP | R = RESCAN + AUTO')
        print('AUTO: S = STOP/RESET | SPACE = EMERGENCY STOP')
        print('MOTOR AUTOMATION:', ENABLE_MOTOR_AUTOMATION)
        print('B = RETREAT AFTER FINISH / HEADING DRIFT / BLOCK TOO FAR SIDEWAYS')
        print('AFTER RETREAT: AUTOMATIC FRESH SCAN AND REPLAN')
        print('INVALID PREP: STOP AND RETRY SCAN UP TO', SCAN_TIMEOUT_SEC, 'SECONDS')
        print('AUTO RETREAT RED BLOCK CHECK: ON | LEGACY MANUAL IGNORE:', IGNORE_RED_BLOCKS_WHEN_RETREATING)
        print('AUTO RETREAT AFTER PUSH:', AUTO_RETREAT_AFTER_PUSH)
        print('AUTO EXIT:', AUTO_EXIT_PULSES, 'verified reverse pulses; min', AUTO_EXIT_MIN_PROGRESS_PX, 'px movement')
        print('ADAPTIVE PREP:', circle.CIRCLE_BACKOFF_CANDIDATES_PX, '| SWEEP RADIUS:', circle.CIRCLE_SWEEP_RADIUS_PX, '| MARGIN:', circle.CIRCLE_SWEEP_MARGIN_PX)
        print('VERIFY MEASURED SWEEP RADIUS BEFORE POWERED TEST')
        print('PREP CAMERA EDGE: HARD', PREP_EDGE_HARD_PX, 'px | PREFERRED', PREP_EDGE_PREFERRED_PX, 'px')
        print('W ZONE LOADED FROM zones_circle.json | center=', zone[:2],
              '| radius=', zone[2], 'px | safe radius=',
              max(0, zone[2] - COMPLETION_INNER_MARGIN_PX), 'px')
        print('W SIZE NOTE: shrinking W changes INSIDE/DONE, final pixel check and body limit;'
              ' it does NOT change the 110px target-matching gate')
        print('TARGET RECOVERY: STOP + WAIT', TARGET_RECOVERY_WAIT_SEC,
              's | stable', TARGET_RECOVERY_STABLE_FRAMES,
              'frames | original 110px lock and push-lane gate preserved')
        print('RETREAT STEERING: deadband', RETREAT_STEERING_DEADBAND_DEG,
              'deg | Kp', RETREAT_STEERING_KP, '| max trim', RETREAT_STEERING_MAX_PWM, 'PWM')
        print('MODE: SIX VERIFIED REVERSE PULSES, THEN FRESH SCAN; NO PREP RETURN')
        print('WARNING: POSITION RED BLOCKS CLEAR OF APPROACH AND REVERSE PATH')
        print('ARUCO DROPOUT: STOP, WAIT', ARUCO_DROPOUT_TIMEOUT_SEC, 's, STABLE', ARUCO_RESUME_STABLE_FRAMES, 'frames')
        print('RETREAT VISION RECOVERY: STOP, WAIT', RETREAT_VISION_WAIT_SEC, 's, STABLE', RETREAT_VISION_STABLE_FRAMES, 'frames')
        print('RED TRACKING: NEAREST PLAUSIBLE CONTOUR; SPLIT/AMBIGUITY ALLOWED')
        print('MERGE GUARD: OUTSIDE RED IN PUSH LANE + IN-W GAIN, 3 FRAMES')
        print('PUSH: APPROACH-AWARE RETRIES; BOUNDED BY VERIFIED MOTION AND MAX STEPS')
        print('PUSH LIMIT: BODY POSITION LIMIT => HOLD, NEVER FALSE SUCCESS')
        while True:
            ok, raw = camera.read()
            if not ok or raw is None or raw.shape[:2] != (720, 1280):
                if runner is not None and ENABLE_MOTOR_AUTOMATION:
                    runner.controller.hold('CAMERA FAILURE')
                break
            height, width = raw.shape[:2]
            frame, markers = detect_shared_markers(raw, detector)
            robots = adapt_home_markers(markers)
            robot = robots.get(0)
            _, _, mask = block_detector.detect(raw.copy())
            groups = groups_from_mask(mask, zone)
            if manual.fault:
                # A failed STOP/drive command permanently disarms motion.
                pass
            elif manual.active:
                manual.observe(robot)
            else:
                runner.controller.task.live_robots = robots
                runner.tick(groups, robot, mask, width, height)
                if retreat is not None and ENABLE_MOTOR_AUTOMATION:
                    retreat.tick(robot, groups, robots, width, height)
                if ENABLE_MOTOR_AUTOMATION and not manual.fault:
                    mission.tick(runner, retreat, groups, robot, robots, width, height, mask)
            if robot is not None and not was_visible:
                vision_diagnostic(camera, raw, markers, 'RESTORED' if missing_reported else 'VISIBLE')
                missing_reported = False
            elif robot is None and not missing_reported:
                vision_diagnostic(camera, raw, markers, 'MISSING')
                missing_reported = True
            was_visible = robot is not None
            cx, cy, r = zone
            cv2.circle(frame, (cx, cy), r, (0, 190, 0), 3)
            cv2.putText(frame, 'W', (cx-12, cy+8), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 200, 0), 2)
            for i, group in enumerate(groups, start=1):
                x,y,bw,bh = group['box']
                if runner.selected is group and runner.lock_active:
                    color, label = (255,0,255), 'LOCKED'
                elif group['inside']:
                    color, label = (0,200,0), 'DONE'
                else:
                    color, label = (0,220,255), 'WAIT'
                cv2.rectangle(frame, (x,y), (x+bw,y+bh), color, 2)
                cv2.putText(frame, f'{i} {label}', (x,max(115,y-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
            cv2.rectangle(frame, (0,0), (width,148), (25,25,25), -1)
            waiting = sum(not g['inside'] for g in groups)
            mode_label = 'MANUAL' if manual.active else ('FAULT - CUT POWER' if manual.fault else 'AUTO / IDLE')
            lines = [f'STAGE 3.12.9 | TOTAL {len(groups)} | WAITING {waiting} | FINISHED {runner.completed}',
                     f'MODE: {mode_label} | {manual.message}'[:105],
                     f'MISSION: {mission.state} | {mission.message}'[:105],
                     f'RETREAT: {retreat.state} {retreat.message}'[:105],
                     ('MANUAL W/A/S/D PULSE | SPACE STOP | R AUTO RESCAN | Q QUIT'
                      if manual.active else
                      'T AUTO | M MANUAL TAKEOVER | S RESET | SPACE STOP | Q QUIT')]
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (12,22+29*i), cv2.FONT_HERSHEY_SIMPLEX,
                            .53, (255,255,255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('m'):
                manual.engage(runner, retreat, mission)
            elif key in (ord('q'), 27):
                break
            elif manual.fault:
                if key != 255:
                    print('MANUAL FAULT LOCKOUT - CUT MOTOR POWER AND RESTART')
            elif manual.active:
                if key in (ord('w'), ord('a'), ord('s'), ord('d')):
                    manual.pulse(key)
                elif key == ord('r'):
                    manual.resume(runner, retreat, mission)
                elif key == 32:
                    manual.stop()
                elif key == ord('t'):
                    print('T DENIED: PRESS R TO RESCAN AND RESUME')
                elif key == ord('b'):
                    print('B DENIED IN MANUAL MODE: USE S FOR REVERSE PULSE')
            elif key == 32:
                # Emergency stop also disarms the automatic mission.
                if not base.stop():
                    manual.fault = True
                    print('EMERGENCY STOP FAILED - CUT MOTOR POWER')
                else:
                    retreat.cancel()
                    runner.stop('SPACE EMERGENCY STOP')
                    mission.reset()
                    if retreat.state == 'FAULT' or runner.controller.mode == 'FAULT':
                        manual.fault = True
                        print('STOP RESET FAILED - CUT MOTOR POWER')
                    else:
                        print('EMERGENCY STOP CONFIRMED - AUTO CANCELLED')
            elif key == ord('t'):
                if not ENABLE_MOTOR_AUTOMATION:
                    print('MOTOR AUTOMATION DISABLED')
                else:
                    mission.begin(runner, retreat)
            elif key == ord('b'):
                if mission.state in ('SCAN', 'WORK', 'RETREAT'):
                    print('B DENIED: AUTONOMOUS MISSION ACTIVE - PRESS S FIRST')
                    continue
                controller = runner.controller
                # Only explicitly recoverable post-push failures are allowed.
                # An arbitrary HOLD/FAULT (vision, comms, target loss)
                # must NOT authorize an unattended reverse movement.
                after_finish = controller.mode == 'FINISHED'
                hold_message = str(controller.message)
                drift_hold = (
                    controller.mode == 'HOLD'
                    and 'HEADING DRIFT AFTER PUSH' in hold_message
                )
                sideways_hold = (
                    controller.mode == 'HOLD'
                    and 'BLOCK TOO FAR SIDEWAYS' in hold_message
                )
                if not ENABLE_MOTOR_AUTOMATION:
                    print('MOTOR DISABLED')
                elif runner.lock_active:
                    print('B DENIED: PUSH CONTROLLER STILL ACTIVE')
                elif retreat.state != 'IDLE':
                    print('B DENIED: RETREAT STATE', retreat.state)
                elif not (after_finish or drift_hold or sideways_hold):
                    print('B REQUIRES FINISHED OR RECOVERABLE POST-PUSH HOLD')
                else:
                    if drift_hold:
                        print('MANUAL RECOVERY: HEADING DRIFT HOLD')
                    elif sideways_hold:
                        print('MANUAL RECOVERY: SIDEWAYS HOLD - RETREAT FIRST')
                    if retreat.request(robot, groups, robots, width, height):
                        print('REPLAN SEQUENCE: AFTER RETREAT DONE, PRESS S THEN T')
            elif key == ord('s'):
                mission.reset()
                if ENABLE_MOTOR_AUTOMATION:
                    retreat.cancel()
                    runner.stop()
                    if retreat.state == 'FAULT' or runner.controller.mode == 'FAULT':
                        manual.fault = True
                        print('STOP RESET FAILED - CUT MOTOR POWER')
                else:
                    runner.status = 'VISUAL MODE RESET'
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if manual.active or manual.fault:
            if not base.stop():
                print('FINAL MANUAL STOP FAILED - CUT MOTOR POWER')
        if retreat is not None and ENABLE_MOTOR_AUTOMATION:
            retreat.stop_checked()
        if runner is not None and ENABLE_MOTOR_AUTOMATION:
            if not runner.controller.task.stop_checked():
                print('STOP FAILED - CUT MOTOR POWER')
        camera.release()
        cv2.destroyAllWindows()
        print('Stage 3.12 continuous mission exited')


if __name__ == '__main__':
    main()
