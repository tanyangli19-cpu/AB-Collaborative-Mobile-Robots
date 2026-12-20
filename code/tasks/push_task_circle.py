
"""
Stage 3.6.1 - Robot A Circular Workspace

G: Navigate
A: Align
C: Push once
R: Retry visual verification
S: Stop / reset
Q: Quit

Changes:
1. Adaptive circle PREP: 200/190/180/170 px
2. One automatic NAV + ALIGN retry after
   BODY POSITION OUT OF TOLERANCE
3. Original push_task.py remains unchanged

IMPORTANT:
Test with ONE isolated red group first.
Keep the physical motor power cutoff accessible.
"""

import math
import time
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    CAMERA_ID,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    CAMERA_FPS,
    ROBOT_NAMES,
)

from vision.camera import open_camera
from vision.aruco_detector import ArucoRobotDetector
from vision.block_detector import BlockDetector

from control.push_planner import (
    w_zone,
    plan_circle,
    find_red_outside_circle,
    block_inside_circle,
)

from tasks import push_task as base


# ===== Circle-only ground test settings =====

# Circle rotation clearance is checked locally using the calibrated body center.
# Keep the inherited rectangular threshold disabled in this process.
base.MIN_ROTATE_CLEARANCE_PX = 0

# Stage 3.12 boundary update (circle mode only):
# Allow preparation points and robot reference positions anywhere inside
# the camera image, rather than imposing an additional 10% image margin.
# This adjusts the base module only within this running Python process.
# Keep all existing ArUco dropout, stop, navigation and motor safeguards.
base.SAFE_MARGIN = 0.0

# Increase the stopped vision recovery window.
# Robot still stops immediately when vision is lost.
base.VISION_TIMEOUT = 4.0


WINDOW = "Robot A - Stage 3.6.1 CIRCLE"

ROBOT_ID = 0

# Circle-only preparation distance.
# Original rectangular version remains at 240.
CIRCLE_BACKOFF_PX = 200
CIRCLE_BACKOFF_CANDIDATES_PX = (200, 190, 180, 170)
CIRCLE_PREP_EDGE_HARD_PX = 60
CIRCLE_PREP_EDGE_PREFERRED_PX = 100
# PROVISIONAL value, NOT a measured footprint. Measure the maximum distance
# from calibrated rotation center to every outer corner (including push board)
# at the current camera setup and replace this before powered testing.
CIRCLE_SWEEP_RADIUS_PX = 120.0
CIRCLE_SWEEP_MARGIN_PX = 10.0


def rotation_clearance(point, boxes):
    """Conservative full-circle red-box clearance; not a table-edge guarantee."""
    required = CIRCLE_SWEEP_RADIUS_PX + CIRCLE_SWEEP_MARGIN_PX
    if not boxes:
        return False, "ROTATION CLEARANCE UNKNOWN"
    actual = base.block_clearance({"x": point[0], "y": point[1]}, boxes)
    return actual >= required, f"ROTATION CLEARANCE {actual:.1f}/{required:.1f}px"


# Only one automatic recovery attempt.
MAX_AUTO_RECOVERIES = 1


# ============================================================
# Circle completion adapter
# ============================================================

def circle_completion_check(block, zone):
    return block_inside_circle(block, zone)


# The original PushTask references this function
# from the push_task module.
#
# Redirect only within this running process.
# The original source file is not modified.
base.block_inside_H = circle_completion_check


# ============================================================
# Circle PushTask
# ============================================================


class CirclePushTask(base.PushTask):

    def __init__(self, geometry, zone):

        super().__init__(geometry, zone)

        self.auto_recovery_count = 0
        self.auto_recovery_pending = False
        self.auto_recovery_active = False
        # Outer multi-group runner supplies all red boxes for the current frame.
        self.planning_groups = None
        self.prep_validator = None
        self.live_robots = None
        self.rotation_escape_count = 0
        self.rotation_escape_pending = None
        self.nav.realign_tolerance = 20
        self.nav.align_tolerance = 12

    # Circle-only navigation accuracy
    def start_navigation(self, center, preview):

        self.rotation_escape_count = 0
        self.rotation_escape_pending = None
        # Keep the original navigation logic
        super().start_navigation(center, preview)

        # Override tolerance only after NAV starts
        if self.state == "NAV":
            self.nav.distance_tolerance = 30
            print("PREP SELECTED | BACKOFF=%.1fpx | POINT=%s" % (
                math.dist(center, self.target), tuple(map(round, self.target))))
            print(
                    "CIRCLE NAV TOLERANCE:",
                    self.nav.distance_tolerance
            )

    def preview(self, robot, center, boxes, w, h):
        """Choose one feasible PREP; same logic used by parent controller."""
        if robot is None:
            return None, "ARUCO MISSING"
        body = base.chassis_pose(robot, self.geometry)
        robot_pos = (body["x"], body["y"])
        if not base.safe_point(robot_pos, w, h):
            return None, "BODY NEAR EDGE"
        if center is None or not boxes:
            return None, "NO RED OUTSIDE W"
        bounds = base.group_bounds(boxes)
        if bounds is None:
            return None, "INVALID RED GROUP"
        if max(bounds[2]-bounds[0], bounds[3]-bounds[1]) > base.MAX_GROUP_SPAN_PX:
            return None, "GROUP TOO SPREAD"
        all_boxes = ([g['box'] for g in self.planning_groups]
                     if self.planning_groups is not None else boxes)
        fallback = None
        failures = []
        for distance in CIRCLE_BACKOFF_CANDIDATES_PX:
            result = plan_circle(center, self.zone, distance, w, h)
            if result is None:
                failures.append(f"{distance}: NO SAFE CIRCLE PLAN")
                continue
            prep, goal, heading = result
            edge = min(prep[0], w-prep[0], prep[1], h-prep[1])
            if edge < CIRCLE_PREP_EDGE_HARD_PX or not base.safe_point(prep,w,h):
                failures.append(f"{distance}: PREP EDGE {edge:.0f}px")
                continue
            clear, why = rotation_clearance(prep, all_boxes)
            if not clear:
                failures.append(f"{distance}: {why}")
                continue
            if base.path_crosses_blocks(robot_pos, prep, boxes):
                failures.append(f"{distance}: PATH CROSSES BLOCKS")
                continue
            if self.prep_validator is not None:
                clear, why = self.prep_validator(robot_pos, prep)
                if not clear:
                    failures.append(f"{distance}: {why}")
                    continue
            note = ("INTERIOR PREP" if edge >= CIRCLE_PREP_EDGE_PREFERRED_PX
                    else f"PREP EDGE CAUTION ({edge:.0f}px)")
            reason = f"CIRCLE PLAN OK | BACKOFF={distance}px | {note}"
            if edge >= CIRCLE_PREP_EDGE_PREFERRED_PX:
                return result, reason
            if fallback is None:
                fallback = (result, reason)
        if fallback is not None:
            return fallback
        return None, "NO VALID ADAPTIVE PREP: " + "; ".join(failures)

    def _rotation_allowed(self, robot, boxes):
        if robot is None:
            return False, "ROTATION POSE UNKNOWN"
        body = base.chassis_pose(robot, self.geometry)
        all_boxes = ([g['box'] for g in self.planning_groups]
                     if self.planning_groups is not None else boxes)
        return rotation_clearance((body['x'],body['y']), all_boxes)

    def begin_align(self, robot, center, boxes, w, h):
        if self.state == "AT_PREP":
            clear, why = self._rotation_allowed(robot, boxes)
            if not clear:
                self.hold("PREP ROTATION DENIED - " + why)
                return
        return super().begin_align(robot, center, boxes, w, h)

    def _escape_path(self, body, all_boxes, w, h):
        # Only move away from obstacles; never relax the rotation gate.
        if not all_boxes or not self.live_robots or 2 not in self.live_robots:
            return False, "B POSE OR RED UNKNOWN"
        try:
            g = json.loads((ROOT / "data/robot_b_geometry.json").read_text())
            if g["camera_resolution"] != [w, h] or g["aruco_id"] != 2:
                return False, "B GEOMETRY MISMATCH"
            other = base.chassis_pose(self.live_robots[2],
                (g["marker_forward_offset_px"], g["marker_right_offset_px"]))
        except (OSError, ValueError, KeyError, TypeError):
            return False, "B GEOMETRY UNKNOWN"
        p = (body['x'], body['y'])
        a = math.radians(body['angle'])
        initial = [base.block_clearance(body, [box]) for box in all_boxes]
        if min(initial) < CIRCLE_SWEEP_RADIUS_PX:
            return False, "TOO CLOSE FOR ESCAPE"
        required = CIRCLE_SWEEP_RADIUS_PX + CIRCLE_SWEEP_MARGIN_PX
        previous = initial
        for d in range(0, 51, 5):
            x, y = p[0]-d*math.cos(a), p[1]-d*math.sin(a)
            if min(x, y, w-x, h-y) < required:
                return False, "CAMERA EDGE"
            if math.hypot(x-other['x'], y-other['y']) < 260:
                return False, "B IN ESCAPE CORRIDOR"
            distances = [base.block_clearance({'x':x,'y':y}, [box]) for box in all_boxes]
            if any(v < min(required, old)-1e-6 for v, old in zip(distances, initial)):
                return False, "RED IN ESCAPE CORRIDOR"
            if any(old < required and v < prev-1e-6 for v, prev, old in zip(distances, previous, initial)):
                return False, "REVERSE DOES NOT MOVE AWAY"
            previous = distances
        if min(previous) < required:
            return False, "REVERSE DOES NOT RESTORE CLEARANCE"
        return True, "CLEAR"

    def tick_navigation(self, robot, center, boxes, w, h):
        if self.state == "NAV" and robot is not None and center is not None:
            body = base.chassis_pose(robot, self.geometry)
            all_boxes = ([g['box'] for g in self.planning_groups]
                         if self.planning_groups is not None else boxes)
            now = time.monotonic()
            if self.rotation_escape_pending is not None:
                if now < self.phase_until:
                    return
                old, clearance = self.rotation_escape_pending
                self.rotation_escape_pending = None
                d = math.hypot(body['x']-old['x'], body['y']-old['y'])
                a = math.radians(old['angle'])
                reverse = -(body['x']-old['x'])*math.cos(a)-(body['y']-old['y'])*math.sin(a)
                yaw = abs((body['angle']-old['angle']+180)%360-180)
                gain = base.block_clearance(body, all_boxes)-clearance
                if not (2 <= reverse <= 50 and d <= 50 and yaw <= 5 and gain >= 1):
                    self.hold("ROTATION ESCAPE NOT VERIFIED - INSPECT")
                    return
                print(f"ROTATION ESCAPE VERIFIED | reverse={reverse:.1f}px gain={gain:.1f}px")
                self.nav.reset()
                self.phase = "READY"
                return
            if self.phase == "READY" and now-self.last_command >= base.COMMAND_INTERVAL:
                import copy
                _, _, _, _, mode = copy.copy(self.nav).calculate(body, self.target)
                if mode.startswith("ALIGN"):
                    clear, why = self._rotation_allowed(robot, boxes)
                    if not clear:
                        if not self.stop_checked():
                            return
                        if (self.rotation_escape_count >= 3 or now-self.started >= base.MAX_NAV_TIME
                                or self.locked_block is None or math.dist(center,self.locked_block)>base.GROUP_MOVE_PX):
                            self.hold("ROTATION ESCAPE LIMIT OR TARGET MOVED - " + why)
                            return
                        safe, reason = self._escape_path(body, all_boxes, w, h)
                        if not safe:
                            self.hold("ROTATION ESCAPE DENIED - " + reason)
                            return
                        self.rotation_escape_count += 1
                        print(f"ROTATION ESCAPE {self.rotation_escape_count}/3 | {why}")
                        if not base.execute_local_pulse(-95, -95, 0.10):
                            self.fault("ROTATION ESCAPE PULSE FAILED / OUTCOME UNKNOWN")
                            return
                        self.rotation_escape_pending = (body, base.block_clearance(body, all_boxes))
                        self.last_command = time.monotonic()
                        self.phase = "SETTLE"
                        self.phase_until = self.last_command + 0.55
                        return
        if self.state == "POSE_ALIGN" and robot is not None and center is not None:
            clear, why = self._rotation_allowed(robot, boxes)
            if not clear:
                self.hold("ROTATION DENIED - " + why)
                return
        return super().tick_navigation(robot, center, boxes, w, h)

    def reset(self, reason):

        self.rotation_escape_pending = None
        # Intercept only the specific alignment drift.
        # All other reset causes retain original logic.
        drift = (
            reason == "BODY POSITION OUT OF TOLERANCE"
            and self.state == "POSE_ALIGN"
        )

        can_retry = (
            drift
            and self.auto_recovery_count < MAX_AUTO_RECOVERIES
        )

        super().reset(reason)

        # Never schedule movement after a failed STOP.
        if self.state != "IDLE":
            self.auto_recovery_pending = False
            self.auto_recovery_active = False
            return

        if can_retry:

            self.auto_recovery_count += 1
            self.auto_recovery_pending = True
            self.auto_recovery_active = False

            print(
                "AUTO RECOVERY:",
                self.auto_recovery_count,
                "/",
                MAX_AUTO_RECOVERIES,
            )

            print(
                "Robot stopped. Replanning NAV + ALIGN."
            )

        else:

            self.auto_recovery_pending = False
            self.auto_recovery_active = False

            if drift:
                print(
                    "AUTO RECOVERY LIMIT REACHED."
                )
                print(
                    "Manual inspection required."
                )

    def manual_reset(self):

        # Used by S: explicitly cancel recovery.
        self.auto_recovery_pending = False
        self.auto_recovery_active = False
        self.auto_recovery_count = 0

        super().reset("MANUAL STOP")

    def start_manual_navigation(self, center, preview):

        # A new G command starts a new manual attempt.
        self.auto_recovery_pending = False
        self.auto_recovery_active = False
        self.auto_recovery_count = 0

        self.start_navigation(center, preview)

    def tick_auto_recovery(
        self,
        robot,
        center,
        boxes,
        preview,
        w,
        h,
    ):
        """
        Recover from a position drift during ALIGN.

        Sequence:
        STOP (already performed by reset)
        -> stable PLAN
        -> NAV
        -> AT_PREP
        -> ALIGN

        Never automatically initiates a PUSH.
        """

        if self.state == "FAULT":
            self.auto_recovery_pending = False
            self.auto_recovery_active = False
            return

        if self.auto_recovery_pending:

            if robot is None:
                return

            if preview is None:
                return

            if self.state != "IDLE":
                return

            # Observe stable plan before restarting.
            if self.stable_frames < base.PLAN_STABLE_FRAMES:
                return

            print("AUTO RECOVERY: START NAV")

            self.start_navigation(
                center,
                preview,
            )

            if self.state == "NAV":
                self.auto_recovery_pending = False
                self.auto_recovery_active = True

            return

        if not self.auto_recovery_active:
            return

        if self.state == "AT_PREP":

            if robot is None or center is None:
                self.manual_reset()
                return

            print("AUTO RECOVERY: START ALIGN")

            self.begin_align(
                robot,
                center,
                boxes,
                w,
                h,
            )

            return

        if self.state == "POSE_READY":

            self.auto_recovery_active = False

            print(
                "AUTO RECOVERY COMPLETE."
            )
            print(
                "POSE READY - press C to push."
            )

            return

        if self.state not in (
            "NAV",
            "POSE_ALIGN",
            "PAUSED",
            "IDLE",
        ):

            # Stop automatic recovery if the original
            # controller enters an unexpected state.
            self.auto_recovery_active = False

        if self.state == "IDLE":
            self.auto_recovery_active = False


# ============================================================
# Main
# ============================================================

def main():

    camera = open_camera(
        CAMERA_ID,
        FRAME_WIDTH,
        FRAME_HEIGHT,
        CAMERA_FPS,
    )

    detector = ArucoRobotDetector(
        ROBOT_NAMES
    )

    block_detector = BlockDetector()

    task = None

    cv2.namedWindow(
        WINDOW,
        cv2.WINDOW_NORMAL,
    )

    print("=== STAGE 3.6.1 CIRCLE ===")
    print("G NAV | A ALIGN | C PUSH")
    print("R RECHECK | S STOP | Q QUIT")
    print("CIRCLE BACKOFF CANDIDATES:", CIRCLE_BACKOFF_CANDIDATES_PX)
    print("MAX AUTO RECOVERIES:", MAX_AUTO_RECOVERIES)
    print("ONE RED GROUP ONLY")

    try:

        ok, first = camera.read()

        if not ok:
            raise RuntimeError("Camera read failed")

        h, w = first.shape[:2]

        geometry = base.load_geometry(w, h)

        zone = w_zone(w, h)

        print("Loaded circle W:", zone)
        print("Loaded geometry:", geometry)

        task = CirclePushTask(
            geometry,
            zone,
        )

        if not task.stop_checked():
            raise RuntimeError(
                "INITIAL MOTOR STOP FAILED"
            )

        while True:

            ok, raw = camera.read()

            if not ok:

                if not task.stop_checked():
                    print("CUT MOTOR POWER NOW")

                break

            h, w = raw.shape[:2]

            frame, robots = detector.detect(
                raw.copy()
            )

            robot = robots.get(ROBOT_ID)

            _, _, mask = block_detector.detect(
                raw.copy()
            )

            center, boxes = find_red_outside_circle(
                mask,
                zone,
            )

            preview, reason = task.preview(
                robot,
                center,
                boxes,
                w,
                h,
            )

            if task.state == "IDLE":
                task.observe_plan(preview)

            # Original navigation / push state machine.
            task.tick(
                robot,
                center,
                boxes,
                mask,
                w,
                h,
            )

            # Optional one-time recovery after drift.
            task.tick_auto_recovery(
                robot,
                center,
                boxes,
                preview,
                w,
                h,
            )

            # ========================================
            # Draw circular workspace W
            # ========================================

            cx, cy, radius = zone

            cv2.circle(
                frame,
                (cx, cy),
                radius,
                (0, 190, 0),
                3,
            )

            cv2.circle(
                frame,
                (cx, cy),
                5,
                (0, 190, 0),
                -1,
            )

            cv2.putText(
                frame,
                "W - WORKSPACE",
                (cx - 85, cy - radius - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 190, 0),
                2,
            )

            # ========================================
            # Draw red regions
            # ========================================

            for x, y, bw, bh in boxes:

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + bw, y + bh),
                    (0, 255, 255),
                    2,
                )

            if center is not None:

                cv2.circle(
                    frame,
                    tuple(map(int, center)),
                    6,
                    (0, 255, 255),
                    -1,
                )

            # ========================================
            # Draw preparation point
            # ========================================

            if preview is not None:

                prep, goal, heading = preview

                prep_pt = tuple(map(int, prep))
                goal_pt = tuple(map(int, goal))

                cv2.circle(
                    frame,
                    prep_pt,
                    12,
                    (255, 0, 255),
                    2,
                )

                cv2.arrowedLine(
                    frame,
                    prep_pt,
                    goal_pt,
                    (0, 220, 220),
                    2,
                    tipLength=0.06,
                )

                cv2.putText(
                    frame,
                    "PREP",
                    (
                        prep_pt[0] + 12,
                        prep_pt[1] - 10,
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 255),
                    2,
                )

            # ========================================
            # Draw locked navigation point
            # ========================================

            if task.target is not None:

                cv2.circle(
                    frame,
                    tuple(map(int, task.target)),
                    17,
                    (255, 180, 0),
                    2,
                )

            # ========================================
            # Draw robot A
            # ========================================

            if robot is not None:

                body = base.chassis_pose(
                    robot,
                    geometry,
                )

                bx = int(body["x"])
                by = int(body["y"])

                cv2.circle(
                    frame,
                    (bx, by),
                    7,
                    (0, 255, 0),
                    -1,
                )

                a = math.radians(
                    body["angle"]
                )

                cv2.arrowedLine(
                    frame,
                    (bx, by),
                    (
                        int(bx + 75 * math.cos(a)),
                        int(by + 75 * math.sin(a)),
                    ),
                    (255, 100, 0),
                    3,
                )

            # ========================================
            # Tracked red position
            # ========================================

            if task.tracked_red is not None:

                cv2.circle(
                    frame,
                    tuple(map(int, task.tracked_red)),
                    11,
                    (255, 0, 255),
                    2,
                )

            if task.red_candidate is not None:

                x, y, bw, bh = (
                    task.red_candidate["box"]
                )

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + bw, y + bh),
                    (255, 0, 255),
                    2,
                )

            # ========================================
            # Status
            # ========================================

            cv2.rectangle(
                frame,
                (0, 0),
                (w, 150),
                (25, 25, 25),
                -1,
            )

            recovery_status = (
                f"{task.auto_recovery_count}/"
                f"{MAX_AUTO_RECOVERIES}"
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
                    f"RECOVERY: {recovery_status} | "
                    "G NAV | A ALIGN | C PUSH | S STOP"
                ),
            ]

            for i, line in enumerate(lines):

                cv2.putText(
                    frame,
                    line[:115],
                    (12, 22 + i * 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF

            # ========================================
            # Controls
            # ========================================

            if key == ord("g"):

                if not (
                    task.auto_recovery_pending
                    or task.auto_recovery_active
                ):
                    task.start_manual_navigation(
                        center,
                        preview,
                    )

            elif key == ord("a"):

                if not (
                    task.auto_recovery_pending
                    or task.auto_recovery_active
                ):
                    task.begin_align(
                        robot,
                        center,
                        boxes,
                        w,
                        h,
                    )

            elif key == ord("c"):

                if not (
                    task.auto_recovery_pending
                    or task.auto_recovery_active
                ):
                    task.start_push(
                        robot,
                        mask,
                        w,
                        h,
                    )

            elif key == ord("r"):

                task.retry_verification()

            elif key == ord("s"):

                task.manual_reset()

            elif key in (ord("q"), 27):

                break

            if (
                cv2.getWindowProperty(
                    WINDOW,
                    cv2.WND_PROP_VISIBLE,
                ) < 1
            ):
                break

    finally:

        if task is not None:

            if not task.stop_checked():
                print("CUT MOTOR POWER NOW")

        else:

            if not base.stop():
                print("CUT MOTOR POWER NOW")

        camera.release()
        cv2.destroyAllWindows()

        print("Stage 3.6.1 circle test exited")


if __name__ == "__main__":
    main()
