
"""
Robot A - Stage 3.4.1
Improved red-block tracking and verification.

G: navigate
A: pose alignment
C: one short push
R: retry visual verification without moving
S: stop and reset
Q: quit

No cumulative travel limit.
No blind pushing after vision failure.
"""

import sys
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    CAMERA_ID, FRAME_WIDTH, FRAME_HEIGHT,
    CAMERA_FPS, ROBOT_NAMES
)
from vision.camera import open_camera
from vision.aruco_detector import ArucoRobotDetector
from vision.block_detector import BlockDetector
from control.navigation import Navigator
from control.robot_client import pulse as local_pulse, stop
from control.push_planner import (
    h_zone, find_red_group, plan,
    group_bounds, block_clearance,
    path_crosses_blocks
)


WINDOW = "Robot A - Stage 3.4.1"
GEOMETRY_FILE = ROOT / "data" / "robot_geometry.json"

ROBOT_ID = 0
MARKER_TO_FRONT_DEG = 0.0

# Navigation: preserve working Stage 3.4
BACKOFF_PX = 240
SAFE_MARGIN = 0.10
MAX_GROUP_SPAN_PX = 190

NAV_TOLERANCE_PX = 60
POSITION_TOLERANCE_PX = 60
LATERAL_TOLERANCE_PX = 45
HEADING_TOLERANCE_DEG = 8

PLAN_STABLE_FRAMES = 4
PLAN_JITTER_PX = 18
GROUP_MOVE_PX = 45
GROUP_MOVE_FRAMES = 3

POSE_CONFIRM_FRAMES = 3
MAX_POSE_TIME = 30.0
MAX_ALIGN_PULSES = 14
MIN_ROTATE_CLEARANCE_PX = 185

COMMAND_INTERVAL = 0.15
TURN_PULSE = 0.15
FINE_TURN_PULSE = 0.07
TURN_SETTLE = 0.25

MAX_NAV_TIME = 40.0
VISION_TIMEOUT = 1.2
RECOVERY_FRAMES = 3

# Push: preserve tested motor settings
PUSH_PWM = 115
# Straight-push wheel compensation: tested 126:120 ratio, scaled to 115 PWM.
PUSH_LEFT_PWM = 130
PUSH_RIGHT_PWM = 130
# Vision-based steering between short push pulses. Keep this gentle:
# positive heading error means target heading > current heading, and
# L > R steers toward positive heading (same convention as NAV).
PUSH_STEERING_DEADBAND_DEG = 2.5
PUSH_STEERING_KP = 0.65
PUSH_STEERING_MAX_TRIM_PWM = 6
PUSH_PULSE_SEC = 0.15
PUSH_SETTLE_SEC = 0.35

MAX_SINGLE_STEP_PX = 125
MAX_RED_STEP_PX = 110
MAX_PUSH_STEPS = 30

PUSH_HEADING_LIMIT_DEG = 23
MIN_BLOCK_AHEAD_PX = 15
MAX_BLOCK_AHEAD_PX = 360
MAX_LATERAL_TO_BLOCK_PX = 85

# Visual tracking
TRACK_RADIUS_PX = 175
TRACK_MIN_AREA_PX = 25
MAX_UNEXPECTED_RED_SHIFT_PX = 35

VERIFY_STABLE_FRAMES = 3
VERIFY_STABILITY_PX = 15
VERIFY_TIMEOUT_SEC = 5.0
RECHECK_TIMEOUT_SEC = 6.0

RED_MOVE_THRESHOLD_PX = 12
RED_FORWARD_MIN_PX = 6
RED_SIDE_LIMIT_PX = 45

H_ZONE_MARGIN_PX = 5

NAV_DRIVE_PULSE = 0.15

def execute_local_pulse(left, right, seconds):
    """A only. One firmware-timed pulse; ACK follows local motor stop.
    No retries or duration clamping. Failure must be handled by caller.
    Seconds interface preserves existing S2 push-duration overrides.
    """
    if not math.isfinite(seconds):
        return False
    ms = int(round(seconds * 1000))
    if not 20 <= ms <= 150:
        print(f"INVALID LOCAL PULSE DURATION: {ms} ms")
        return False
    print(f"LOCAL PULSE | L={left} R={right} ms={ms}")
    return local_pulse(int(left), int(right), ms)


def dist(a, b):
    return math.hypot(
        a[0] - b[0],
        a[1] - b[1]
    )


def angle_error(target, current):
    return (target - current + 180) % 360 - 180


def push_wheel_pwm(heading_error_deg):
    """Return gently corrected forward wheel PWM for one verified push pulse.

    Heading error is measured from the latest ArUco observation, not estimated
    during the pulse. Positive error => increase left / decrease right PWM.
    """
    trim = 0
    if abs(heading_error_deg) > PUSH_STEERING_DEADBAND_DEG:
        trim = int(round(max(
            -PUSH_STEERING_MAX_TRIM_PWM,
            min(PUSH_STEERING_MAX_TRIM_PWM,
                PUSH_STEERING_KP * heading_error_deg),
        )))
    left = max(0, min(255, PUSH_LEFT_PWM + trim))
    right = max(0, min(255, PUSH_RIGHT_PWM - trim))
    return left, right, trim


def safe_point(p, w, h):
    return (
        p is not None
        and w * SAFE_MARGIN < p[0] < w * (1-SAFE_MARGIN)
        and h * SAFE_MARGIN < p[1] < h * (1-SAFE_MARGIN)
    )


def lateral_error(p, target, heading):
    a = math.radians(heading)
    dx = p[0] - target[0]
    dy = p[1] - target[1]
    return abs(-math.sin(a)*dx + math.cos(a)*dy)


def load_geometry(w, h):
    with open(GEOMETRY_FILE, encoding="utf-8") as f:
        data = json.load(f)

    if data["camera_resolution"] != [w, h]:
        raise ValueError(
            "Camera resolution changed: recalibrate"
        )

    forward = float(
        data["marker_forward_offset_px"]
    )
    right = float(
        data["marker_right_offset_px"]
    )
    rms = float(data["fit_rms_px"])

    if not all(
        math.isfinite(x) for x in (forward, right, rms)
    ) or rms > 12:
        raise ValueError("Invalid geometry calibration")

    return forward, right


def chassis_pose(robot, geometry):
    forward, right = geometry
    a = math.radians(robot["angle"])
    c, s = math.cos(a), math.sin(a)

    return {
        "x": robot["x"] - forward*c + right*s,
        "y": robot["y"] - forward*s - right*c,
        "angle": (
            robot["angle"] + MARKER_TO_FRONT_DEG
        ) % 360
    }


def block_inside_H(block, zone):
    if block is None:
        return False

    x, y, w, h = block["box"]
    x1, y1, x2, y2 = zone
    m = H_ZONE_MARGIN_PX

    return (
        x >= x1+m and y >= y1+m
        and x+w <= x2-m
        and y+h <= y2-m
    )


def track_red(mask, anchor, expected=None):
    """
    Follow one red contour, including inside H.

    Uses:
      1. Last observed red position
      2. Optional predicted position after robot motion

    The prediction helps locate a moved block,
    but is NOT proof that the block moved.

    Returns (block, diagnostic).
    """
    if mask is None or anchor is None:
        return None, "NO_MASK_OR_ANCHOR"

    binary = np.where(
        mask > 0, 255, 0
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    total = len(contours)
    valid = []
    small = 0

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < TRACK_MIN_AREA_PX:
            small += 1
            continue

        m = cv2.moments(contour)
        if m["m00"] <= 0:
            continue

        center = (
            m["m10"] / m["m00"],
            m["m01"] / m["m00"]
        )

        d_old = dist(center, anchor)

        d_pred = (
            dist(center, expected)
            if expected is not None
            else d_old
        )

        if min(d_old, d_pred) > TRACK_RADIUS_PX:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        # The predicted position can improve ranking,
        # but continuity with the old location matters.
        score = 0.5*d_old + 0.5*d_pred

        valid.append({
            "center": center,
            "box": (x, y, w, h),
            "area": area,
            "score": score
        })

    if not valid:
        return None, (
            f"NO_RED_CANDIDATE contours={total} "
            f"small={small}"
        )

    valid.sort(key=lambda x: (x["score"], -x["area"]))

    best = valid[0]

    return best, (
        f"RED_FOUND candidates={len(valid)} "
        f"area={best['area']:.0f}"
    )


class PushTask:

    def __init__(self, geometry, zone):
        self.geometry = geometry
        self.zone = zone

        self.nav = Navigator()
        self.nav.align_tolerance = 15
        self.nav.realign_tolerance = 30

        self.state = "IDLE"
        self.phase = "READY"
        self.message = "READY"

        self.target = None
        self.heading = None
        self.locked_block = None

        self.last_preview = None
        self.stable_frames = 0
        self.group_move_frames = 0

        self.started = 0
        self.last_command = 0
        self.phase_until = 0

        self.lost_at = None
        self.paused_from = None
        self.recovery_frames = 0

        self.pose_frames = 0
        self.align_pulses = 0

        self.push_steps = 0
        self.tracked_red = None
        self.red_before = None
        self.red_candidate = None

        self.push_last_body = None

        self.verify_deadline = 0
        self.verify_frames = 0
        self.verify_reason = "NONE"
        self.last_diagnostic_time = 0

        self.last_body_step = 0
        self.last_red_move = 0
        self.last_forward = 0
        self.last_side = 0

    # ---------- State ----------

    def stop_checked(self):
        if not stop():
            self.state = "FAULT"
            self.message = "STOP FAILED - CUT POWER"
            print(self.message)
            return False
        return True

    def reset(self, reason):
        if self.state == "FAULT":
            print("FAULT LOCKED - RESTART")
            return

        if not self.stop_checked():
            return

        self.state = "IDLE"
        self.phase = "READY"
        self.message = reason

        self.target = None
        self.heading = None
        self.locked_block = None

        self.last_preview = None
        self.stable_frames = 0
        self.group_move_frames = 0
        self.pose_frames = 0

        self.push_steps = 0
        self.tracked_red = None
        self.red_before = None
        self.red_candidate = None
        self.push_last_body = None

        self.verify_frames = 0
        self.verify_reason = "NONE"

        self.last_body_step = 0
        self.last_red_move = 0
        self.last_forward = 0
        self.last_side = 0

        print(reason)

    def fault(self, reason):
        stopped = self.stop_checked()
        self.state = "FAULT"
        self.message = reason + (" - RESTART REQUIRED" if stopped else " - STOP FAILED - CUT POWER")
        print(self.message)

    def hold(self, reason, recheck=False):
        if self.state == "FAULT":
            self.stop_checked()
            return
        if not self.stop_checked():
            return

        self.state = (
            "PUSH_RECHECK" if recheck else "PUSH_HOLD"
        )
        self.message = reason

        print(reason)

        if recheck:
            print("R = RETRY VISION, WITHOUT MOVING")
        else:
            print("S = RESET, THEN G/A AGAIN")

    # ---------- Navigation (unchanged behaviour) ----------

    def observe_plan(self, preview):
        if preview is None:
            self.last_preview = None
            self.stable_frames = 0
            return

        point = preview[0]

        if (
            self.last_preview is not None
            and dist(
                point, self.last_preview
            ) <= PLAN_JITTER_PX
        ):
            self.stable_frames += 1
        else:
            self.stable_frames = 1

        self.last_preview = point

    def preview(self, robot, center, boxes, w, h):
        if robot is None:
            return None, "ARUCO MISSING"

        body = chassis_pose(robot, self.geometry)
        p = (body["x"], body["y"])

        if not safe_point(p, w, h):
            return None, "BODY NEAR EDGE"

        if center is None or not boxes:
            return None, "NO RED GROUP"

        bounds = group_bounds(boxes)

        if max(
            bounds[2]-bounds[0],
            bounds[3]-bounds[1]
        ) > MAX_GROUP_SPAN_PX:
            return None, "GROUP TOO SPREAD"

        result = plan(center, self.zone, BACKOFF_PX)

        if result is None:
            return None, "NO PLAN"

        prep, goal, heading = result

        if not safe_point(prep, w, h):
            return None, "PREP OUTSIDE IMAGE"

        if path_crosses_blocks(p, prep, boxes):
            return None, "PATH CROSSES BLOCKS"

        return result, "PLAN OK"

    def start_navigation(self, center, preview):
        if self.state != "IDLE":
            print("G requires IDLE - press S")
            return

        if (
            center is None
            or preview is None
            or self.stable_frames < PLAN_STABLE_FRAMES
        ):
            print("Cannot start: unstable plan")
            return

        if not self.stop_checked():
            return

        self.target = tuple(preview[0])
        self.heading = float(preview[2])
        self.locked_block = tuple(center)

        self.nav.reset()
        self.nav.distance_tolerance = NAV_TOLERANCE_PX

        self.started = time.monotonic()
        self.last_command = 0
        self.group_move_frames = 0

        self.state = "NAV"
        self.phase = "READY"
        self.message = "NAVIGATING"

        print(
            "APPROACH START | BODY prep="
            f"{tuple(map(round, self.target))}"
        )

    def begin_align(self, robot, center, boxes, w, h):
        if self.state != "AT_PREP":
            print("A requires AT_PREP")
            return

        if robot is None or center is None:
            self.reset("VISION MISSING - REPLAN")
            return

        if dist(
            center, self.locked_block
        ) > GROUP_MOVE_PX:
            self.reset("BLOCK MOVED - REPLAN")
            return

        body = chassis_pose(robot, self.geometry)
        p = (body["x"], body["y"])

        if not safe_point(p, w, h):
            self.reset("BODY NEAR EDGE")
            return

        if block_clearance(
            body, boxes
        ) < MIN_ROTATE_CLEARANCE_PX:
            self.reset("ROTATION CLEARANCE TOO SMALL")
            return

        if not self.stop_checked():
            return

        self.state = "POSE_ALIGN"
        self.phase = "READY"
        self.message = "POSE ALIGNING"

        self.started = time.monotonic()
        self.last_command = 0
        self.pose_frames = 0
        self.align_pulses = 0

        print(
            f"POSE ALIGN START | "
            f"BODY target={self.target} "
            f"heading={self.heading:+.1f}"
        )

    def pose_measure(self, robot):
        body = chassis_pose(robot, self.geometry)
        p = (body["x"], body["y"])

        d = dist(p, self.target)
        e = angle_error(self.heading, body["angle"])
        lateral = lateral_error(
            p, self.target, self.heading
        )

        return d, e, lateral

    def pause(self):
        previous = self.state

        if not self.stop_checked():
            return

        self.paused_from = previous
        self.state = "PAUSED"
        self.phase = "READY"

        self.lost_at = time.monotonic()
        self.recovery_frames = 0

        self.message = "VISION LOST - STOP"
        print(self.message)

    def tick_navigation(self, robot, center, boxes, w, h):
        if self.state not in (
            "NAV", "POSE_ALIGN", "PAUSED"
        ):
            return

        now = time.monotonic()

        if (
            center is not None
            and self.locked_block is not None
            and dist(
                center, self.locked_block
            ) > GROUP_MOVE_PX
        ):
            self.group_move_frames += 1
        else:
            self.group_move_frames = 0

        if self.group_move_frames >= GROUP_MOVE_FRAMES:
            self.reset("BLOCK MOVED - REPLAN")
            return

        if self.state == "PAUSED":
            visible = (
                robot is not None
                and center is not None
            )

            if visible:
                body = chassis_pose(
                    robot, self.geometry
                )
                visible = safe_point(
                    (body["x"], body["y"]), w, h
                )

            if visible:
                self.recovery_frames += 1
            else:
                self.recovery_frames = 0

            if now-self.lost_at >= VISION_TIMEOUT:
                self.reset("VISION TIMEOUT - STOP")

            elif self.recovery_frames >= RECOVERY_FRAMES:
                self.state = self.paused_from
                self.phase = "READY"
                self.last_command = 0

                if self.state == "NAV":
                    self.nav.reset()

                print("VISION RECOVERED")
            return

        if robot is None or center is None:
            self.pause()
            return

        body = chassis_pose(robot, self.geometry)
        p = (body["x"], body["y"])

        if not safe_point(p, w, h):
            self.reset("BODY IMAGE EDGE - STOP")
            return

        if (
            self.state == "NAV"
            and now-self.started >= MAX_NAV_TIME
        ):
            self.reset("NAV TIMEOUT - STOP")
            return

        if self.state == "POSE_ALIGN":
            if now-self.started >= MAX_POSE_TIME:
                self.reset("POSE TIMEOUT - STOP")
                return

            if block_clearance(
                body, boxes
            ) < MIN_ROTATE_CLEARANCE_PX:
                self.reset("ROTATION CLEARANCE LOST")
                return

        if self.phase == "SETTLE":
            if now >= self.phase_until:
                self.phase = "READY"
            return

        if now-self.last_command < COMMAND_INTERVAL:
            return

        if self.state == "NAV":
            left, right, d, e, mode = (
                self.nav.calculate(body, self.target)
            )

            if mode == "DONE":
                if not self.stop_checked():
                    return

                self.state = "AT_PREP"
                self.phase = "READY"
                self.message = (
                    f"AT PREP | BODY D={d:.1f}px"
                )
                print(self.message)
                return

            print(
                f"NAV {mode} | "
                f"L={left} R={right} "
                f"D={d:.1f} E={e:+.1f}"
            )

            duration = (FINE_TURN_PULSE if abs(e) <= 30 else TURN_PULSE) if mode.startswith("ALIGN") else NAV_DRIVE_PULSE
            if not execute_local_pulse(left, right, duration):
                self.fault("NAV PULSE FAILED / OUTCOME UNKNOWN")
                return
            # ACK arrives after local stop. Never issue another pulse from this frame.
            self.last_command = time.monotonic()
            self.phase = "SETTLE"
            self.phase_until = self.last_command + TURN_SETTLE
            return

        if self.state == "POSE_ALIGN":
            d, e, lateral = self.pose_measure(robot)

            print(
                f"POSE | BODY D={d:.1f}px "
                f"E={e:+.1f}deg "
                f"LATERAL={lateral:.1f}px"
            )

            if (
                d > POSITION_TOLERANCE_PX
                or lateral > LATERAL_TOLERANCE_PX
            ):
                self.reset(
                    "BODY POSITION OUT OF TOLERANCE"
                )
                return

            if abs(e) <= HEADING_TOLERANCE_DEG:
                self.pose_frames += 1
                self.last_command = now

                if self.pose_frames >= POSE_CONFIRM_FRAMES:
                    if not self.stop_checked():
                        return

                    self.state = "POSE_READY"
                    self.phase = "READY"
                    self.message = (
                        f"POSE READY | D={d:.1f}px "
                        f"E={e:+.1f}deg "
                        f"L={lateral:.1f}px"
                    )
                    print(self.message)
                return

            self.pose_frames = 0

            if self.align_pulses >= MAX_ALIGN_PULSES:
                self.reset("ALIGN PULSE LIMIT - STOP")
                return

            speed = self.nav.turn_speed

            if e > 0:
                left, right = speed, -speed
            else:
                left, right = -speed, speed

            duration = FINE_TURN_PULSE if abs(e) <= 30 else TURN_PULSE
            if not execute_local_pulse(left, right, duration):
                self.fault("POSE PULSE FAILED / OUTCOME UNKNOWN")
                return
            self.last_command = time.monotonic()
            self.phase = "SETTLE"
            self.phase_until = self.last_command + TURN_SETTLE
            self.align_pulses += 1

    # ---------- Push ----------

    def push_geometry(self, body, red):
        dx = red["center"][0]-body["x"]
        dy = red["center"][1]-body["y"]

        a = math.radians(body["angle"])

        ahead = (
            dx*math.cos(a)+dy*math.sin(a)
        )
        lateral = abs(
            -dx*math.sin(a)+dy*math.cos(a)
        )

        return ahead, lateral

    def start_push(self, robot, mask, w, h):
        if self.state not in (
            "POSE_READY", "PUSH_READY"
        ):
            print(
                "C requires POSE_READY / PUSH_READY"
            )
            return

        if robot is None:
            print("C denied: ArUco missing")
            return

        if self.push_steps >= MAX_PUSH_STEPS:
            self.hold("STEP CAP - REPLAN")
            return

        body = chassis_pose(robot, self.geometry)
        p = (body["x"], body["y"])

        if not safe_point(p, w, h):
            self.hold("ROBOT NEAR IMAGE EDGE")
            return

        e = angle_error(
            self.heading, body["angle"]
        )

        if abs(e) > PUSH_HEADING_LIMIT_DEG:
            self.hold("HEADING DRIFT - REPLAN")
            return

        if self.state == "POSE_READY":
            d, pe, lateral = self.pose_measure(robot)

            if (
                d > POSITION_TOLERANCE_PX
                or abs(pe) > HEADING_TOLERANCE_DEG
                or lateral > LATERAL_TOLERANCE_PX
            ):
                print("C denied: initial pose invalid")
                return

            self.tracked_red = self.locked_block

        red, reason = track_red(
            mask, self.tracked_red
        )

        if red is None:
            print("C denied:", reason)
            return

        if dist(
            red["center"], self.tracked_red
        ) > MAX_UNEXPECTED_RED_SHIFT_PX:
            self.hold("RED TARGET SHIFT - REPLAN")
            return

        if block_inside_H(red, self.zone):
            if not self.stop_checked():
                return

            self.state = "PUSH_COMPLETE"
            self.message = "PUSH COMPLETE - RED IN H"
            print(self.message)
            return

        ahead, lateral = self.push_geometry(
            body, red
        )

        print(
            "PRE-PUSH CHECK | "
            f"AHEAD={ahead:.1f}px "
            f"LATERAL={lateral:.1f}px "
            f"HEADING E={e:+.1f}deg"
        )

        if not (
            MIN_BLOCK_AHEAD_PX
            <= ahead
            <= MAX_BLOCK_AHEAD_PX
        ):
            self.hold("BLOCK NOT AHEAD - REPLAN")
            return

        if lateral > MAX_LATERAL_TO_BLOCK_PX:
            self.hold("BLOCK TOO FAR SIDEWAYS")
            return

        self.red_before = red
        self.push_last_body = p

        self.push_steps += 1
        self.state = "PUSH_PULSE"
        self.message = "PUSHING"

        # Use the heading already checked against PUSH_HEADING_LIMIT_DEG.
        # Never steer blindly within the pulse; verify vision before next push.
        push_left, push_right, steering_trim = push_wheel_pwm(e)
        print(
            f"PUSH STEP {self.push_steps} | "
            f"HEADING E={e:+.1f}deg | TRIM={steering_trim:+d} | "
            f"PWM L={push_left} R={push_right}"
        )

        if not execute_local_pulse(push_left, push_right, PUSH_PULSE_SEC):
            self.fault("PUSH PULSE FAILED / OUTCOME UNKNOWN")
            return

        self.state = "PUSH_SETTLE"
        self.message = "STOPPED - SETTLING"

        self.phase_until = (
            time.monotonic()+PUSH_SETTLE_SEC
        )

        self.verify_frames = 0
        self.red_candidate = None
        self.verify_reason = "SETTLING"

    def start_verification(self, duration):
        if not self.stop_checked():
            return

        self.state = "PUSH_VERIFY"
        self.message = "VERIFYING RED AND ARUCO"

        self.verify_deadline = (
            time.monotonic()+duration
        )
        self.verify_frames = 0
        self.red_candidate = None
        self.verify_reason = "STARTED"
        self.last_diagnostic_time = 0

        print(
            "PUSH VERIFY START | "
            f"timeout={duration:.1f}s"
        )

    def retry_verification(self):
        if self.state != "PUSH_RECHECK":
            print("R requires PUSH_RECHECK")
            return

        print("RECHECK: NO MOTOR MOVEMENT")
        self.start_verification(
            RECHECK_TIMEOUT_SEC
        )

    def finish_push(self, robot, red):
        body = chassis_pose(robot, self.geometry)
        p = (body["x"], body["y"])

        body_step = dist(
            p, self.push_last_body
        )

        red_step = dist(
            red["center"],
            self.red_before["center"]
        )

        dx = (
            red["center"][0]
            - self.red_before["center"][0]
        )
        dy = (
            red["center"][1]
            - self.red_before["center"][1]
        )

        a = math.radians(self.heading)

        forward = dx*math.cos(a)+dy*math.sin(a)
        side = abs(
            -dx*math.sin(a)+dy*math.cos(a)
        )

        e = angle_error(
            self.heading, body["angle"]
        )

        self.last_body_step = body_step
        self.last_red_move = red_step
        self.last_forward = forward
        self.last_side = side

        print(
            "PUSH RESULT | "
            f"BODY STEP={body_step:.1f}px | "
            f"RED MOVE={red_step:.1f}px | "
            f"FORWARD={forward:+.1f}px | "
            f"SIDE={side:.1f}px | "
            f"HEADING E={e:+.1f}deg"
        )

        if body_step > MAX_SINGLE_STEP_PX:
            self.hold("SINGLE STEP TOO LARGE")
            return

        if red_step > MAX_RED_STEP_PX:
            self.hold("RED POSITION JUMP")
            return

        if abs(e) > PUSH_HEADING_LIMIT_DEG:
            self.hold("HEADING DRIFT AFTER PUSH")
            return

        if side > RED_SIDE_LIMIT_PX:
            self.hold("BLOCK MOVED SIDEWAYS")
            return

        if forward < -RED_MOVE_THRESHOLD_PX:
            self.hold("BLOCK MOVED BACKWARDS")
            return

        # Successful tracking of this push.
        self.tracked_red = red["center"]
        self.push_last_body = p

        if block_inside_H(red, self.zone):
            if not self.stop_checked():
                return

            self.state = "PUSH_COMPLETE"
            self.message = "PUSH COMPLETE - RED IN H"
            print(self.message)
            return

        self.state = "PUSH_READY"

        if (
            red_step >= RED_MOVE_THRESHOLD_PX
            and forward >= RED_FORWARD_MIN_PX
        ):
            self.message = (
                f"BLOCK MOVED {red_step:.1f}px "
                "- NEXT C ALLOWED"
            )
        else:
            self.message = (
                f"NO CLEAR MOVE {red_step:.1f}px "
                "- INSPECT BEFORE NEXT C"
            )

        print(self.message)

    def tick_push(self, robot, mask, w, h):
        now = time.monotonic()

        if self.state == "PUSH_SETTLE":
            if now < self.phase_until:
                return

            self.start_verification(
                VERIFY_TIMEOUT_SEC
            )
            return

        if self.state != "PUSH_VERIFY":
            return

        if now >= self.verify_deadline:
            self.hold(
                "VISION VERIFY TIMEOUT | "
                + self.verify_reason,
                recheck=True
            )
            return

        if robot is None:
            self.verify_frames = 0
            self.red_candidate = None
            self.verify_reason = "ARUCO MISSING"
            return

        body = chassis_pose(
            robot, self.geometry
        )
        p = (body["x"], body["y"])

        if not safe_point(p, w, h):
            self.hold("BODY NEAR EDGE AFTER PUSH")
            return

        body_delta = (
            p[0]-self.push_last_body[0],
            p[1]-self.push_last_body[1]
        )

        # Prediction assists SEARCH ONLY.
        expected = (
            self.red_before["center"][0]
            + 0.65*body_delta[0],
            self.red_before["center"][1]
            + 0.65*body_delta[1]
        )

        red, reason = track_red(
            mask,
            self.red_before["center"],
            expected
        )

        if red is None:
            self.verify_frames = 0
            self.red_candidate = None
            self.verify_reason = reason
            return

        move = dist(
            red["center"],
            self.red_before["center"]
        )

        if move > MAX_RED_STEP_PX:
            self.verify_frames = 0
            self.red_candidate = None
            self.verify_reason = (
                f"RED STEP TOO LARGE {move:.1f}px"
            )
            return

        if self.red_candidate is None:
            self.verify_frames = 1

        elif dist(
            red["center"],
            self.red_candidate["center"]
        ) <= VERIFY_STABILITY_PX:
            self.verify_frames += 1

        else:
            self.verify_frames = 1

        self.red_candidate = red

        self.verify_reason = (
            f"{reason} | "
            f"stable={self.verify_frames}/"
            f"{VERIFY_STABLE_FRAMES}"
        )

        if (
            now-self.last_diagnostic_time >= 1.0
            and self.verify_frames < VERIFY_STABLE_FRAMES
        ):
            print(
                "VERIFY STATUS | "
                + self.verify_reason
            )
            self.last_diagnostic_time = now

        if self.verify_frames >= VERIFY_STABLE_FRAMES:
            self.finish_push(robot, red)

    def tick(self, robot, center, boxes, mask, w, h):
        if self.state in (
            "PUSH_SETTLE",
            "PUSH_VERIFY"
        ):
            self.tick_push(robot, mask, w, h)
        else:
            self.tick_navigation(
                robot, center, boxes, w, h
            )


def main():
    camera = open_camera(
        CAMERA_ID,
        FRAME_WIDTH,
        FRAME_HEIGHT,
        CAMERA_FPS
    )

    detector = ArucoRobotDetector(
        ROBOT_NAMES
    )
    block_detector = BlockDetector()

    task = None

    cv2.namedWindow(
        WINDOW, cv2.WINDOW_NORMAL
    )

    print("=== ROBOT A - STAGE 3.4.1 ===")
    print("G navigate | A pose | C push")
    print("R retry vision | S reset | Q quit")
    print("NO BLIND PUSHING")

    try:
        ok, first = camera.read()
        if not ok:
            raise RuntimeError("Camera read failed")

        h, w = first.shape[:2]

        geometry = load_geometry(w, h)
        zone = h_zone(w, h)

        print(
            "Loaded rotation geometry:",
            geometry
        )

        task = PushTask(geometry, zone)

        if not task.stop_checked():
            raise RuntimeError("Initial STOP failed")

        while True:
            ok, raw = camera.read()
            if not ok:
                task.reset("CAMERA READ FAILED")
                break

            h, w = raw.shape[:2]

            frame, robots = detector.detect(
                raw.copy()
            )
            robot = robots.get(ROBOT_ID)

            _, _, mask = block_detector.detect(
                raw.copy()
            )

            center, boxes = find_red_group(
                mask, zone
            )

            preview, reason = task.preview(
                robot, center, boxes, w, h
            )

            if task.state == "IDLE":
                task.observe_plan(preview)

            task.tick(
                robot, center, boxes,
                mask, w, h
            )

            # Draw H
            x1, y1, x2, y2 = zone

            cv2.rectangle(
                frame,
                (x1, y1), (x2, y2),
                (0, 200, 0), 2
            )

            cv2.putText(
                frame, "H",
                (x1+5, y1+24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (0, 200, 0), 2
            )

            # Red contours outside H
            for x, y, bw, bh in boxes:
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+bw, y+bh),
                    (0, 255, 255), 2
                )

            if center is not None:
                cv2.circle(
                    frame,
                    tuple(map(int, center)),
                    5, (0, 255, 255), -1
                )

            if preview is not None:
                prep, _, _ = preview
                cv2.circle(
                    frame,
                    tuple(map(int, prep)),
                    12, (255, 0, 255), 2
                )

            if task.target is not None:
                cv2.circle(
                    frame,
                    tuple(map(int, task.target)),
                    17, (255, 180, 0), 2
                )

            if robot is not None:
                body = chassis_pose(
                    robot, geometry
                )
                bx, by = int(body["x"]), int(body["y"])

                cv2.circle(
                    frame, (bx, by), 7,
                    (0, 255, 0), -1
                )

                cv2.line(
                    frame,
                    (
                        int(robot["x"]),
                        int(robot["y"])
                    ),
                    (bx, by),
                    (255, 150, 0), 2
                )

                a = math.radians(body["angle"])

                cv2.arrowedLine(
                    frame,
                    (bx, by),
                    (
                        int(bx+75*math.cos(a)),
                        int(by+75*math.sin(a))
                    ),
                    (255, 100, 0), 3
                )

            if (
                task.target is not None
                and task.heading is not None
            ):
                a = math.radians(task.heading)
                px, py = task.target

                cv2.arrowedLine(
                    frame,
                    (int(px), int(py)),
                    (
                        int(px+110*math.cos(a)),
                        int(py+110*math.sin(a))
                    ),
                    (0, 220, 220), 2
                )

            if task.tracked_red is not None:
                rp = tuple(
                    map(int, task.tracked_red)
                )
                cv2.circle(
                    frame, rp, 11,
                    (255, 0, 255), 2
                )

            if task.red_candidate is not None:
                x, y, bw, bh = (
                    task.red_candidate["box"]
                )

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+bw, y+bh),
                    (255, 0, 255), 2
                )

            cv2.rectangle(
                frame,
                (0, 0), (w, 150),
                (25, 25, 25), -1
            )

            lines = [
                f"STATE: {task.state} | {task.message}",
                f"PLAN: {reason}",
                (
                    f"PUSH STEPS: {task.push_steps} | "
                    f"BODY STEP: {task.last_body_step:.1f}px"
                ),
                (
                    f"RED: {task.last_red_move:.1f}px | "
                    f"FORWARD: {task.last_forward:+.1f}px | "
                    f"SIDE: {task.last_side:.1f}px"
                ),
                (
                    "G NAV | A ALIGN | C PUSH | "
                    "R RECHECK | S RESET | Q QUIT"
                )
            ]

            for i, line in enumerate(lines):
                cv2.putText(
                    frame,
                    line[:115],
                    (12, 22+i*27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1, cv2.LINE_AA
                )

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("g"):
                task.start_navigation(
                    center, preview
                )

            elif key == ord("a"):
                task.begin_align(
                    robot, center, boxes, w, h
                )

            elif key == ord("c"):
                task.start_push(
                    robot, mask, w, h
                )

            elif key == ord("r"):
                task.retry_verification()

            elif key == ord("s"):
                task.reset("MANUAL STOP")

            elif key in (ord("q"), 27):
                break

            if cv2.getWindowProperty(
                WINDOW,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                break

    finally:
        if task is not None:
            if not task.stop_checked():
                print("CUT MOTOR POWER NOW")
        else:
            if not stop():
                print("CUT MOTOR POWER NOW")

        camera.release()
        cv2.destroyAllWindows()
        print("Robot A Stage 3.4.1 exited")


if __name__ == "__main__":
    main()
