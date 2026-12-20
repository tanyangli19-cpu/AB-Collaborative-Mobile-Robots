
"""
Rotation Center Calibration - Robot A / B

Run:
    python calibrate_rotation_center_ab.py --robot B
    python calibrate_rotation_center_ab.py --robot A

Controls:
    J = short left turn
    L = short right turn
    C = capture stationary pose
    F = fit and save
    S = stop
    Q = quit

Only the selected robot receives motor commands.
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from vision.camera import open_camera
from vision.aruco_detector import ArucoRobotDetector
from control import robot_client
from control import robot_b_client


# Camera settings from your working B vision test
CAMERA_ID = 1
WIDTH = 1280
HEIGHT = 720
FPS = 30

ROBOT_NAMES = {
    0: "Push Robot A",
    1: "Gripper Robot",
    2: "Magnetic Robot B",
}

ROBOT_IDS = {"A": 0, "B": 2}

TURN_PWM = 110
TURN_PULSE_SEC = 0.15
SETTLE_SEC = 0.80

MIN_SAMPLES = 6
MIN_ANGLE_SPAN_DEG = 100
MAX_FIT_RMS_PX = 12.0
SAFE_MARGIN = 0.10

PROJECT_ROOT = Path(__file__).resolve().parent


def motor_pulse(name, left, right):
    try:
        client = robot_client if name == "A" else robot_b_client
        return client.pulse(left, right, int(round(TURN_PULSE_SEC * 1000))) is True
    except Exception as exc:
        print("PULSE ERROR:", exc)
        return False


def motor_stop(name):
    try:
        if name == "A":
            result = robot_client.stop()
        else:
            result = robot_b_client.stop()

        return result is True
    except Exception as exc:
        print("STOP ERROR:", exc)
        return False


def safe_position(robot, width, height):
    if robot is None:
        return False

    x = robot["x"]
    y = robot["y"]

    return (
        SAFE_MARGIN * width < x < (1 - SAFE_MARGIN) * width
        and SAFE_MARGIN * height < y < (1 - SAFE_MARGIN) * height
    )


def angular_span(angles):
    values = sorted(float(a) % 360 for a in angles)

    if len(values) < 2:
        return 0.0

    gaps = [
        values[i + 1] - values[i]
        for i in range(len(values) - 1)
    ]

    gaps.append(values[0] + 360 - values[-1])

    return 360 - max(gaps)


def fit_geometry(samples):
    """
    Same fitting model as the original A calibration.

    marker_x = cx + forward*cos(theta) - right*sin(theta)
    marker_y = cy + forward*sin(theta) + right*cos(theta)

    forward/right are marker offsets relative to
    the robot's rotation center, in image pixels.
    """

    matrix = []
    observations = []

    for sample in samples:
        theta = math.radians(sample["angle"])
        c = math.cos(theta)
        s = math.sin(theta)

        matrix.append([1, 0, c, -s])
        observations.append(sample["x"])

        matrix.append([0, 1, s, c])
        observations.append(sample["y"])

    A = np.asarray(matrix, dtype=float)
    b = np.asarray(observations, dtype=float)

    values, _, rank, _ = np.linalg.lstsq(
        A, b, rcond=None
    )

    if rank < 4:
        raise ValueError("Insufficient angle diversity")

    cx, cy, forward, right = values

    errors = A @ values - b
    rms = math.sqrt(float(np.mean(errors ** 2)))

    point_errors = np.sqrt(
        errors[0::2] ** 2 + errors[1::2] ** 2
    )

    return {
        "rotation_center_x_px": float(cx),
        "rotation_center_y_px": float(cy),
        "marker_forward_offset_px": float(forward),
        "marker_right_offset_px": float(right),
        "marker_offset_radius_px": float(
            math.hypot(forward, right)
        ),
        "rms_coordinate_error_px": float(rms),
        "max_point_error_px": float(np.max(point_errors)),
        "angle_coverage_deg": float(
            angular_span([s["angle"] for s in samples])
        ),
        "sample_count": len(samples),
    }


def predict_center(robot, result):
    """Rotation center in the current camera frame."""

    theta = math.radians(robot["angle"])
    c = math.cos(theta)
    s = math.sin(theta)

    f = result["marker_forward_offset_px"]
    r = result["marker_right_offset_px"]

    cx = robot["x"] - f * c + r * s
    cy = robot["y"] - f * s - r * c

    return int(cx), int(cy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--robot",
        choices=["A", "B"],
        required=True,
        help="Select which robot to calibrate"
    )

    args = parser.parse_args()
    name = args.robot
    robot_id = ROBOT_IDS[name]

    output = PROJECT_ROOT / "data" / (
        "robot_b_geometry.json"
        if name == "B"
        else "robot_a_geometry_check.json"
    )

    print("=" * 45)
    print(f"CALIBRATING ROBOT {name}")
    print(f"ARUCO ID: {robot_id}")
    print(f"OUTPUT: {output}")
    print("J/L: TURN | C: CAPTURE | F: FIT")
    print("S: STOP | Q: QUIT")
    print("At least 6 samples and 100 degrees; recommend 24+ samples / 330+ degrees")
    print(f"MOTION V2 | PWM={TURN_PWM} | ms={round(TURN_PULSE_SEC*1000)} | settle={SETTLE_SEC}s")
    print("PHYSICAL MOTOR CUTOFF REQUIRED; keyboard stop waits for HTTP return")
    print("=" * 45)

    camera = open_camera(
        CAMERA_ID, WIDTH, HEIGHT, FPS
    )

    detector = ArucoRobotDetector(ROBOT_NAMES)

    samples = []
    result = None
    ready_after = time.monotonic() + SETTLE_SEC
    stable_frames = 0
    fault = False

    window = f"Rotation Calibration - ROBOT {name}"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    try:
        if not motor_stop(name):
            fault = True
            print("INITIAL STOP FAILED - CUT MOTOR POWER")

        while True:
            now = time.monotonic()

            ok, raw = camera.read()

            if not ok:
                fault = True
                motor_stop(name)
                print("CAMERA FAILED - CUT MOTOR POWER")
                break

            height, width = raw.shape[:2]
            frame, robots = detector.detect(raw.copy())

            robot = robots.get(robot_id)

            safe = safe_position(robot, width, height)
            if safe and time.monotonic() >= ready_after:
                stable_frames = min(3, stable_frames + 1)
            else:
                stable_frames = 0
            stationary = stable_frames >= 3

            # Highlight selected robot
            if robot is not None:
                px = int(robot["x"])
                py = int(robot["y"])

                cv2.circle(
                    frame, (px, py), 8,
                    (0, 255, 255), -1
                )

                cv2.putText(
                    frame,
                    f"SELECTED: ROBOT {name} / ID {robot_id}",
                    (px + 15, py - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 255, 255), 2
                )

            # Draw captured marker positions
            for i, sample in enumerate(samples, 1):
                p = (
                    int(sample["x"]),
                    int(sample["y"])
                )

                cv2.circle(
                    frame, p, 4, (255, 0, 255), -1
                )

                cv2.putText(
                    frame, str(i),
                    (p[0] + 5, p[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 0, 255), 1
                )

            # Draw fitted rotation center
            if result is not None and robot is not None:
                center = predict_center(robot, result)

                cv2.circle(
                    frame, center, 9,
                    (0, 255, 0), -1
                )

                cv2.line(
                    frame,
                    (int(robot["x"]), int(robot["y"])),
                    center,
                    (0, 255, 0), 2
                )

                cv2.putText(
                    frame,
                    "ROTATION CENTER",
                    (center[0] + 12, center[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 0), 2
                )

            coverage = angular_span(
                [s["angle"] for s in samples]
            )

            if fault:
                status = "FAULT - CUT POWER"
            elif not stationary:
                status = "SETTLING"
            elif robot is None:
                status = "MARKER MISSING"
            else:
                status = "READY"

            cv2.rectangle(
                frame, (0, 0),
                (width, 112),
                (30, 30, 30), -1
            )

            lines = [
                f"ROBOT {name} | ARUCO ID {robot_id} | {status}",
                f"SAMPLES: {len(samples)} | ANGLE: {coverage:.1f} deg",
                "J LEFT | L RIGHT | C CAPTURE | F FIT | S STOP | Q QUIT",
            ]

            for i, line in enumerate(lines):
                cv2.putText(
                    frame, line,
                    (12, 30 + i * 33),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255),
                    2, cv2.LINE_AA
                )

            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("j"), ord("l")):
                if fault or not stationary or not safe:
                    print("TURN DENIED: FAULT / NOT READY / UNSAFE")
                    continue

                # Keep the other robot out of the turning area.
                other_too_close = False

                for other_id, other in robots.items():
                    if other_id == robot_id:
                        continue

                    distance = math.hypot(
                        robot["x"] - other["x"],
                        robot["y"] - other["y"]
                    )

                    if distance < 160:
                        other_too_close = True
                        break

                if other_too_close:
                    print("OTHER ROBOT TOO CLOSE")
                    continue

                if key == ord("j"):
                    left, right = -TURN_PWM, TURN_PWM
                else:
                    left, right = TURN_PWM, -TURN_PWM

                if not motor_pulse(name, left, right):
                    fault = True
                    print("TURN FAILED / OUTCOME UNKNOWN - RESTART REQUIRED")
                    if not motor_stop(name):
                        print("STOP FAILED - CUT MOTOR POWER")
                    continue
                ready_after = time.monotonic() + SETTLE_SEC
                stable_frames = 0
                print(f"LOCAL PULSE | ROBOT {name} | L={left} R={right} ms={round(TURN_PULSE_SEC*1000)}")

            elif key == ord("c"):
                if fault or not stationary or not safe:
                    print("CAPTURE DENIED")
                    continue

                sample = {
                    "x": float(robot["x"]),
                    "y": float(robot["y"]),
                    "angle": float(robot["angle"]),
                }

                if samples:
                    previous = samples[-1]["angle"]

                    difference = abs(
                        (sample["angle"] - previous + 180)
                        % 360 - 180
                    )

                    if difference < 8:
                        print("TURN AT LEAST 8 DEGREES")
                        continue

                samples.append(sample)
                result = None

                print(
                    f"CAPTURE {len(samples)} | "
                    f"x={sample['x']:.1f} "
                    f"y={sample['y']:.1f} "
                    f"angle={sample['angle']:.1f}"
                )

            elif key == ord("f"):
                if fault or not stationary:
                    print("FIT DENIED")
                    continue

                if (
                    len(samples) < MIN_SAMPLES
                    or coverage < MIN_ANGLE_SPAN_DEG
                ):
                    print("NEED >=6 SAMPLES AND >=100 DEGREES")
                    continue

                try:
                    result = fit_geometry(samples)
                except ValueError as exc:
                    print("FIT FAILED:", exc)
                    continue

                print("\n=== FIT RESULT ===")
                print(json.dumps(result, indent=2))

                if (
                    result["rms_coordinate_error_px"]
                    > MAX_FIT_RMS_PX
                ):
                    print("FIT ERROR TOO HIGH - NOT SAVED")
                    continue

                output_data = {
                    "version": 1,
                    "robot": name,
                    "aruco_id": robot_id,
                    "reference": "ArUco marker top direction",
                    "units": "image_pixels",
                    "camera_resolution": [width, height],
                    **result,
                }

                output.parent.mkdir(
                    parents=True, exist_ok=True
                )

                if output.exists():
                    backup = output.with_name(output.stem + ".previous.json")
                    backup.write_bytes(output.read_bytes())
                temp = output.with_suffix(".tmp")
                temp.write_text(json.dumps(output_data, indent=2), encoding="utf-8")
                temp.replace(output)

                print("CALIBRATION SAVED:", output)

            elif key == ord("s"):
                if not motor_stop(name):
                    fault = True
                    print("STOP FAILED - CUT MOTOR POWER")

                stable_frames = 0
                ready_after = time.monotonic() + SETTLE_SEC
                print("STOP")

            elif key in (ord("q"), 27):
                break

            if cv2.getWindowProperty(
                window, cv2.WND_PROP_VISIBLE
            ) < 1:
                break

    finally:
        if not motor_stop(name):
            print("CUT MOTOR POWER NOW")

        camera.release()
        cv2.destroyAllWindows()
        print(f"ROBOT {name} CALIBRATION EXITED")


if __name__ == "__main__":
    main()
