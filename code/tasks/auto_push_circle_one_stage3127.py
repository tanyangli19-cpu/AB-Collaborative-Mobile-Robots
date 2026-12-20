
"""
Stage 3.12.7 - completion-first, approach-aware one-group controller (copied from tested Stage 3.7).

T: start automatic NAV -> ALIGN -> PUSH
S: stop/reset
Q: quit

One isolated red contour only.
No automatic retreat, multi-group selection or detours.
"""

import sys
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
from control.push_planner import (
    w_zone, block_inside_circle
)
from tasks import push_task_circle as circle

base = circle.base
base.PUSH_HEADING_LIMIT_DEG = 30

WINDOW = "Robot A - Stage 3.7 ONE GROUP AUTO"

# Keep False until Arduino's communication-loss
# motor watchdog has been verified.
ENABLE_MOTOR_AUTOMATION = True

AUTO_PUSH_DELAY = 0.20
MAX_NO_MOVE_PUSHES = 2
# Conservative approach grace. Counts only verified forward chassis movement
# while the red block itself remains essentially stationary.
# Pixel threshold is a diagnostic approximation, NOT a calibrated front-bumper distance.
APPROACH_MAX_NO_MOVE_STEPS = 4
APPROACH_MIN_BODY_STEP_PX = 8.0
APPROACH_MIN_AHEAD_PX = 90.0
PUSH_READY_DIAGNOSTIC_INTERVAL_SEC = 1.5
MAX_AUTO_SECONDS = 150.0
PLAN_STABLE_REQUIRED = base.PLAN_STABLE_FRAMES
MIN_RED_AREA = 120


def one_target(mask, zone):
    """
    Only accept one visible red contour.
    Count contours, not physical wooden blocks.

    For this first test, do not add other red
    blocks, even inside the workspace.
    """
    binary = np.uint8(mask > 0) * 255

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    items = [
        c for c in contours
        if cv2.contourArea(c) >= MIN_RED_AREA
    ]

    if len(items) != 1:
        return None, [], (
            f"NEED ONE RED CONTOUR; FOUND {len(items)}"
        )

    contour = items[0]
    box = cv2.boundingRect(contour)

    if block_inside_circle({"box": box}, zone):
        return None, [], "RED ALREADY INSIDE W"

    m = cv2.moments(contour)

    if m["m00"] <= 0:
        return None, [], "INVALID RED TARGET"

    center = (
        m["m10"] / m["m00"],
        m["m01"] / m["m00"]
    )

    return center, [box], "ONE TARGET READY"



class CompletionFirstCircleTask(circle.CirclePushTask):
    """Accept a visually verified in-W delivery before post-push yaw HOLD.

    Does NOT relax heading limits for a block still outside W, and does not
    bypass the original checks for implausible robot/red displacement.
    """

    def finish_push(self, robot, red):
        if robot is not None and red is not None and self.red_before is not None and self.push_last_body is not None:
            body = base.chassis_pose(robot, self.geometry)
            position = (body['x'], body['y'])
            body_step = base.dist(position, self.push_last_body)
            red_step = base.dist(red['center'], self.red_before['center'])
            if (block_inside_circle({'box': red['box']}, self.zone)
                    and body_step <= base.MAX_SINGLE_STEP_PX
                    and red_step <= base.MAX_RED_STEP_PX):
                dx = red['center'][0] - self.red_before['center'][0]
                dy = red['center'][1] - self.red_before['center'][1]
                a = math.radians(self.heading)
                forward = dx * math.cos(a) + dy * math.sin(a)
                if forward >= -base.RED_MOVE_THRESHOLD_PX:
                    # Completion is a STOPPED terminal state, never permission
                    # to keep pushing despite a heading error.
                    if not self.stop_checked():
                        return
                    self.last_body_step = body_step
                    self.last_red_move = red_step
                    self.last_forward = forward
                    self.last_side = abs(-dx * math.sin(a) + dy * math.cos(a))
                    self.tracked_red = red['center']
                    self.state = 'PUSH_COMPLETE'
                    self.message = 'PUSH COMPLETE - VERIFIED RED IN W (POST-PUSH YAW ACCEPTED)'
                    print(self.message, '| BODY STEP=', round(body_step, 1),
                          '| RED MOVE=', round(red_step, 1))
                    return
        return super().finish_push(robot, red)


class OneGroupController:

    def __init__(self, geometry, zone):
        self.task = CompletionFirstCircleTask(
            geometry, zone
        )

        self.mode = "IDLE"
        self.message = "PRESS T TO START"
        self.started = 0.0
        self.last_push = 0.0
        self.last_state = ""
        self.no_move = 0
        self.approach_steps = 0
        self.last_ready_log = 0.0
        self.target_origin = None

    def stop(self, reason="MANUAL STOP"):
        self.task.manual_reset()

        if self.task.state == "FAULT":
            self.mode = "FAULT"
            self.message = "STOP FAILED - CUT POWER"
        else:
            self.mode = "IDLE"
            self.message = reason

        print("AUTO STOP:", self.message)

    def hold(self, reason):
        if self.task.state == "FAULT" or self.mode == "FAULT":
            self.task.stop_checked()
            self.mode = "FAULT"
            self.message = self.task.message
            return
        if not self.task.stop_checked():
            self.mode = "FAULT"
            self.message = "STOP FAILED - CUT POWER"
            return

        self.mode = "HOLD"
        self.message = reason
        print("AUTO HOLD:", reason)

    def start(self):
        if self.mode != "IDLE":
            print("PRESS S BEFORE RESTARTING")
            return

        if not ENABLE_MOTOR_AUTOMATION:
            print(
                "AUTO MOTOR DISABLED: VERIFY ARDUINO "
                "WATCHDOG BEFORE ENABLING"
            )
            return

        if self.task.state != "IDLE":
            print("TASK NOT IDLE")
            return

        if not self.task.stop_checked():
            self.mode = "FAULT"
            return

        self.mode = "PLAN"
        self.message = "VERIFYING TARGET AND PLAN"
        self.started = time.monotonic()
        self.no_move = 0
        self.approach_steps = 0
        self.last_ready_log = 0.0
        self.target_origin = None
        self.last_state = ""

        print("AUTO START - ONE RED GROUP")

    def tick(self, robot, mask, w, h):

        center, boxes, diagnostic = one_target(
            mask, self.task.zone
        )

        preview, reason = self.task.preview(
            robot, center, boxes, w, h
        )

        if self.mode == "IDLE":
            self.task.observe_plan(preview)
            return center, boxes, preview, reason

        if self.mode in (
            "HOLD", "FAULT", "FINISHED"
        ):
            return center, boxes, preview, reason

        now = time.monotonic()

        if now - self.started > MAX_AUTO_SECONDS:
            self.hold("AUTO TASK TIMEOUT")
            return center, boxes, preview, reason

        if self.mode == "PLAN":

            if center is None:
                self.hold(diagnostic)
                return center, boxes, preview, reason

            self.task.observe_plan(preview)

            if preview is None:
                self.message = "WAITING: " + reason
                return center, boxes, preview, reason

            if (
                self.task.stable_frames
                < PLAN_STABLE_REQUIRED
            ):
                return center, boxes, preview, reason

            self.target_origin = center

            self.task.start_navigation(
                center, preview
            )

            if self.task.state == "NAV":
                self.mode = "NAV"
                print("AUTO NAV START")
            else:
                self.hold("NAV DID NOT START")

            return center, boxes, preview, reason
            # Rebuild a stable plan while waiting
            # for the original one-time recovery.
        
        if (
                self.task.state == "IDLE"
                and self.task.auto_recovery_pending
            ):
                self.task.observe_plan(preview)

        # Original tested navigation, rotation and
        # push-verification state machine.
        self.task.tick(
            robot, center, boxes, mask, w, h
        )

        # Original circle recovery:
        # stop -> replan -> NAV -> ALIGN
        self.task.tick_auto_recovery(
            robot, center, boxes, preview, w, h
        )

        state = self.task.state

        if state == "FAULT":
            self.mode = "FAULT"
            self.message = self.task.message
            return center, boxes, preview, reason

        if state in ("PUSH_HOLD", "PUSH_RECHECK"):
            self.hold(self.task.message)
            return center, boxes, preview, reason

        if state == "IDLE":
            if self.task.auto_recovery_pending:
                self.mode = "RECOVERY"
                self.message = "WAITING FOR REPLAN"
                return center, boxes, preview, reason

            if self.mode == "RECOVERY":
                self.hold("AUTO RECOVERY FAILED")
            else:
                self.hold(
                    "TASK RESET: " + self.task.message
                )
            return center, boxes, preview, reason

        if self.mode == "RECOVERY":
            if state == "POSE_READY":
                self.mode = "PUSH"
                self.last_push = now
                print("RECOVERY COMPLETE - AUTO PUSH")
            return center, boxes, preview, reason

        if self.mode == "NAV":
            if state == "AT_PREP":

                self.task.begin_align(
                    robot, center, boxes, w, h
                )

                if self.task.state == "POSE_ALIGN":
                    self.mode = "ALIGN"
                    print("AUTO ALIGN START")

            return center, boxes, preview, reason

        if self.mode == "ALIGN":
            if state == "POSE_READY":
                self.mode = "PUSH"
                self.last_push = now
                print("POSE READY - AUTO PUSH")
            return center, boxes, preview, reason

        if self.mode == "PUSH":

            if state == "PUSH_COMPLETE":
                if not self.task.stop_checked():
                    self.mode = "FAULT"
                    self.message = "STOP FAILED"
                    return center, boxes, preview, reason

                self.mode = "FINISHED"
                self.message = "RED GROUP INSIDE W"
                print("AUTO COMPLETE:", self.message)
                return center, boxes, preview, reason

            if state == "PUSH_READY" and self.last_state != "PUSH_READY":
                # This state is reached AFTER a stopped, vision-verified push.
                # A stationary red block is expected if the pusher has not
                # yet made physical contact. Never infer contact from one
                # pixel threshold alone; bound the number of approach steps.
                moved_red = self.task.last_red_move >= base.RED_MOVE_THRESHOLD_PX
                body_step = float(self.task.last_body_step)
                red_anchor = (self.task.tracked_red if self.task.tracked_red is not None
                              else self.task.locked_block)
                red_now, red_reason = base.track_red(mask, red_anchor)
                ahead = None
                if robot is not None and red_now is not None:
                    body = base.chassis_pose(robot, self.task.geometry)
                    ahead, _ = self.task.push_geometry(body, red_now)
                if moved_red:
                    self.no_move = 0
                    self.approach_steps = 0
                    print(f'AUTO BLOCK MOVING | red={self.task.last_red_move:.1f}px; NEXT PUSH')
                elif (body_step >= APPROACH_MIN_BODY_STEP_PX
                      and ahead is not None and ahead >= APPROACH_MIN_AHEAD_PX):
                    self.approach_steps += 1
                    self.no_move = 0
                    print(f'AUTO APPROACH | body={body_step:.1f}px '
                          f'| red={self.task.last_red_move:.1f}px '
                          f'| ahead={ahead:.1f}px '
                          f'| approach={self.approach_steps}/{APPROACH_MAX_NO_MOVE_STEPS}')
                    if self.approach_steps >= APPROACH_MAX_NO_MOVE_STEPS:
                        self.hold('APPROACH LIMIT - BLOCK STILL NOT MOVING; INSPECT CONTACT')
                        return center, boxes, preview, reason
                else:
                    self.no_move += 1
                    print(f'AUTO NO MOVE | body={body_step:.1f}px '
                          f'| red={self.task.last_red_move:.1f}px '
                          f'| ahead={ahead} | fail={self.no_move}/{MAX_NO_MOVE_PUSHES + 1}')
                    if self.no_move > MAX_NO_MOVE_PUSHES:
                        self.hold('BLOCK NOT MOVING / NO SAFE APPROACH - INSPECT')
                        return center, boxes, preview, reason

            if state in ("POSE_READY", "PUSH_READY"):
                if robot is None:
                    self.hold("ARUCO MISSING BEFORE PUSH")
                    return center, boxes, preview, reason

                elapsed = now - self.last_push
                if elapsed >= AUTO_PUSH_DELAY:
                    # Fresh vision before EVERY movement pulse.
                    anchor = (self.task.tracked_red if self.task.tracked_red is not None
                              else self.task.locked_block)
                    red, why = base.track_red(mask, anchor)
                    if red is None:
                        self.hold("RED NOT VISIBLE: " + why)
                        return center, boxes, preview, reason
                    print(f'AUTO NEXT PUSH | step={self.task.push_steps + 1} '
                          f'| red_move={self.task.last_red_move:.1f}px '
                          f'| approach={self.approach_steps} | no_move={self.no_move}')
                    self.task.start_push(robot, mask, w, h)
                    self.last_push = time.monotonic()
                    if self.task.state in ("PUSH_HOLD", "PUSH_RECHECK", "FAULT"):
                        print(f'AUTO PUSH INTERRUPTED: {self.task.state} | {self.task.message}')
                elif now - self.last_ready_log >= PUSH_READY_DIAGNOSTIC_INTERVAL_SEC:
                    print(f'AUTO WAIT NEXT PUSH | delay remaining={AUTO_PUSH_DELAY - elapsed:.2f}s')
                    self.last_ready_log = now

            self.last_state = self.task.state

        return center, boxes, preview, reason


def main():

    camera = open_camera(
        CAMERA_ID,
        FRAME_WIDTH,
        FRAME_HEIGHT,
        CAMERA_FPS
    )

    detector = ArucoRobotDetector(ROBOT_NAMES)
    block_detector = BlockDetector()

    controller = None

    cv2.namedWindow(
        WINDOW, cv2.WINDOW_AUTOSIZE
    )

    try:
        ok, frame = camera.read()

        if not ok:
            raise RuntimeError("CAMERA NOT READY")

        h, w = frame.shape[:2]

        geometry = base.load_geometry(w, h)
        zone = w_zone(w, h)

        controller = OneGroupController(
            geometry, zone
        )

        if ENABLE_MOTOR_AUTOMATION:
            if not controller.task.stop_checked():
                raise RuntimeError(
                    "INITIAL MOTOR STOP FAILED"
                )

        print("=== STAGE 3.7 AUTO ONE GROUP ===")
        print("WORKSPACE:", zone)
        print(
            "MOTOR AUTOMATION:",
            ENABLE_MOTOR_AUTOMATION
        )
        print("T START | S STOP | Q QUIT")

        while True:
            ok, raw = camera.read()

            if not ok:
                if ENABLE_MOTOR_AUTOMATION:
                    controller.hold("CAMERA ERROR")
                break

            h, w = raw.shape[:2]

            display, robots = detector.detect(
                raw.copy()
            )

            robot = robots.get(0)

            _, _, mask = block_detector.detect(
                raw.copy()
            )

            center, boxes, preview, reason = (
                controller.tick(robot, mask, w, h)
            )

            # Draw W.
            cx, cy, radius = zone

            cv2.circle(
                display, (cx, cy), radius,
                (0, 190, 0), 3
            )

            cv2.putText(
                display, "W - WORKSPACE",
                (cx - 85, cy - radius - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 190, 0), 2
            )

            for x, y, bw, bh in boxes:
                cv2.rectangle(
                    display,
                    (x, y),
                    (x + bw, y + bh),
                    (0, 255, 255), 2
                )

            if preview is not None:
                prep, goal, heading = preview
                cv2.circle(
                    display,
                    tuple(map(int, prep)),
                    12, (255, 0, 255), 2
                )
                cv2.arrowedLine(
                    display,
                    tuple(map(int, prep)),
                    tuple(map(int, goal)),
                    (0, 220, 220), 2
                )

            if controller.task.target is not None:
                cv2.circle(
                    display,
                    tuple(map(int, controller.task.target)),
                    15, (255, 180, 0), 2
                )

            cv2.rectangle(
                display,
                (0, 0), (w, 102),
                (25, 25, 25), -1
            )

            status_lines = [
                (
                    f"MODE: {controller.mode} "
                    f"| TASK: {controller.task.state}"
                ),
                (
                    f"STATUS: {controller.message} "
                    f"| PLAN: {reason}"
                ),
                (
                    f"PUSHES: {controller.task.push_steps} "
                    f"| T AUTO S STOP Q QUIT "
                    f"| MOTOR: {ENABLE_MOTOR_AUTOMATION}"
                ),
            ]

            for i, line in enumerate(status_lines):
                cv2.putText(
                    display,
                    line[:120],
                    (10, 24 + 30 * i),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255),
                    1, cv2.LINE_AA
                )

            cv2.imshow(WINDOW, display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("t"):
                controller.start()

            elif key == ord("s"):
                if ENABLE_MOTOR_AUTOMATION:
                    controller.stop()
                else:
                    controller.mode = "IDLE"
                    controller.message = "VISUAL RESET"

            elif key in (ord("q"), 27):
                break

            if (
                cv2.getWindowProperty(
                    WINDOW,
                    cv2.WND_PROP_VISIBLE
                ) < 1
            ):
                break

    finally:
        if (
            controller is not None
            and ENABLE_MOTOR_AUTOMATION
        ):
            if not controller.task.stop_checked():
                print("CUT MOTOR POWER NOW")

        camera.release()
        cv2.destroyAllWindows()

        print("Stage 3.7 exited")


if __name__ == "__main__":
    main()
