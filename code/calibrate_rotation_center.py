
"""
Calibrate shared robot base geometry.

Controls:
  J = one short left-turn pulse
  L = one short right-turn pulse
  C = capture a stationary ArUco pose
  F = fit geometry and save JSON
  S = stop motors
  Q = stop and quit

Calibrates robot A (ArUco ID 0).
No forward movement or pushing.
"""

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from config import (
    CAMERA_ID,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    CAMERA_FPS,
    ROBOT_NAMES,
)
from vision.camera import open_camera
from vision.aruco_detector import ArucoRobotDetector
from control.robot_client import pulse, stop


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "data" / "robot_geometry.json"

WINDOW = "Rotation Center Calibration"

ROBOT_ID = 0
TURN_PWM = 85
TURN_PULSE_MS = 150
SETTLE_SEC = 0.80

MIN_SAMPLES = 6
MIN_ANGLE_SPAN_DEG = 100
MAX_FIT_RMS_PX = 12.0

SAFE_MARGIN = 0.10


def safe_position(robot, width, height):
    if robot is None:
        return False

    x = robot["x"]
    y = robot["y"]

    return (
        SAFE_MARGIN * width < x
        < (1 - SAFE_MARGIN) * width
        and
        SAFE_MARGIN * height < y
        < (1 - SAFE_MARGIN) * height
    )


def angular_span(angles):
    """Angular coverage of samples, allowing wraparound."""
    values = sorted(
        float(a) % 360 for a in angles
    )

    if len(values) < 2:
        return 0.0

    gaps = [
        values[i + 1] - values[i]
        for i in range(len(values) - 1)
    ]

    gaps.append(
        values[0] + 360 - values[-1]
    )

    return 360 - max(gaps)


def fit_geometry(samples):
    """
    Model marker position in image coordinates:

    x = cx + f*cos(theta) - r*sin(theta)
    y = cy + f*sin(theta) + r*cos(theta)

    cx, cy: fixed rotation center
    f: marker forward offset (pixels)
    r: marker right offset (pixels)

    theta is the ArUco marker's top-edge direction.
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
        raise ValueError(
            "Insufficient angle diversity"
        )

    cx, cy, forward, right = values

    predictions = A @ values
    errors = predictions - b

    rms = math.sqrt(
        float(np.mean(errors ** 2))
    )

    point_errors = np.sqrt(
        errors[0::2] ** 2
        + errors[1::2] ** 2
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
        "max_point_error_px": float(
            np.max(point_errors)
        ),
        "angle_coverage_deg": float(
            angular_span(
                [s["angle"] for s in samples]
            )
        ),
        "sample_count": len(samples),
    }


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

    samples = []

    ready_after = time.monotonic()

    fault = False
    result = None

    print("=== ROTATION CENTER CALIBRATION - MOTION V2 ===")
    print("J: pulse left | L: pulse right")
    print("C: capture pose | F: fit + save")
    print("S: stop | Q: exit")
    print(f"LOCAL PULSE: PWM={TURN_PWM} | {TURN_PULSE_MS} ms | settle={SETTLE_SEC:.2f} s")
    print("Use physical power cutoff if stop cannot be confirmed")
    print("Take at least 6 samples")
    print("Cover at least 100 degrees")
    print("No red blocks or obstacles nearby")

    cv2.namedWindow(
        WINDOW, cv2.WINDOW_AUTOSIZE
    )

    try:
        if not stop():
            fault = True
            print("INITIAL STOP FAILED - CUT POWER")

        ready_after = time.monotonic() + SETTLE_SEC

        while True:
            ok, raw = camera.read()

            if not ok:
                fault = True
                print(
                    "CAMERA FAILED - CUT POWER "
                    "IF MOTORS ARE MOVING"
                )
                if not stop():
                    print("CUT MOTOR POWER NOW")
                break

            height, width = raw.shape[:2]

            frame, robots = detector.detect(
                raw.copy()
            )

            robot = robots.get(ROBOT_ID)

            safe = safe_position(
                robot, width, height
            )

            stationary = (
                time.monotonic() >= ready_after
            )

            if result is not None:
                center = (
                    int(result["rotation_center_x_px"]),
                    int(result["rotation_center_y_px"]),
                )

                cv2.circle(
                    frame,
                    center,
                    8,
                    (0, 255, 0),
                    -1,
                )

                cv2.putText(
                    frame,
                    "FITTED ROTATION CENTER",
                    (center[0] + 12, center[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                )

            # Mark previously collected samples.
            for sample in samples:
                p = (
                    int(sample["x"]),
                    int(sample["y"]),
                )

                cv2.circle(
                    frame,
                    p,
                    4,
                    (255, 0, 255),
                    -1,
                )

            coverage = angular_span(
                [s["angle"] for s in samples]
            )

            status = (
                "FAULT"
                if fault else
                "SETTLING"
                if not stationary else
                "READY"
            )

            cv2.rectangle(
                frame,
                (0, 0),
                (width, 92),
                (25, 25, 25),
                -1,
            )

            lines = [
                f"STATE: {status}",
                (
                    f"SAMPLES: {len(samples)} | "
                    f"COVERAGE: {coverage:.1f} deg"
                ),
                (
                    "J left | L right | "
                    "C capture | F fit | "
                    "S stop | Q quit"
                ),
            ]

            for i, line in enumerate(lines):
                cv2.putText(
                    frame,
                    line,
                    (12, 23 + 26 * i),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("j"), ord("l")):
                if fault:
                    print("FAULT LOCKED - RESTART")
                    continue

                if not stationary:
                    print("Wait for motors to settle")
                    continue

                if not safe:
                    print(
                        "Cannot turn: ArUco missing "
                        "or near image edge"
                    )
                    continue

                if key == ord("j"):
                    left, right = -TURN_PWM, TURN_PWM
                else:
                    left, right = TURN_PWM, -TURN_PWM

                # Firmware stops locally before acknowledging the pulse.
                # No second HTTP request is needed on success.
                print(f"TURN REQUEST | L={left} R={right} | {TURN_PULSE_MS} ms")
                if not pulse(left, right, TURN_PULSE_MS):
                    fault = True
                    print("PULSE FAILED / OUTCOME UNKNOWN - RESTART REQUIRED")
                    if not stop():
                        print("CUT MOTOR POWER NOW")
                    continue

                ready_after = time.monotonic() + SETTLE_SEC
                print(f"PULSE ACK | L={left} R={right} | SETTLING")

            elif key == ord("c"):
                if fault or not stationary or not safe:
                    print(
                        "Cannot capture: "
                        "not stationary/safe"
                    )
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
                        print(
                            "Turn at least 8 degrees "
                            "before next capture"
                        )
                        continue

                samples.append(sample)
                result = None

                print(
                    f"CAPTURE {len(samples)} | "
                    f"x={sample['x']:.1f} "
                    f"y={sample['y']:.1f} "
                    f"angle={sample['angle']:+.1f}"
                )

            elif key == ord("f"):
                if fault or not stationary:
                    print("Cannot fit while moving")
                    continue

                coverage = angular_span(
                    [s["angle"] for s in samples]
                )

                if (
                    len(samples) < MIN_SAMPLES
                    or coverage < MIN_ANGLE_SPAN_DEG
                ):
                    print(
                        "Need >=6 samples and "
                        ">=100 degrees coverage"
                    )
                    continue

                result = fit_geometry(samples)

                print("\n=== FIT RESULT ===")
                print(json.dumps(
                    result,
                    indent=2,
                ))

                if (
                    result["rms_coordinate_error_px"]
                    > MAX_FIT_RMS_PX
                ):
                    print(
                        "FIT ERROR TOO HIGH. "
                        "NOT SAVED."
                    )
                    continue

                # Shared base geometry. Each robot may
                # require its own mounting-angle check.
                output = {
                    "version": 1,
                    "reference": (
                        "ArUco marker top direction"
                    ),
                    "units": "image_pixels",
                    "camera_resolution": [
                        width, height
                    ],
                    "marker_forward_offset_px": (
                        result[
                            "marker_forward_offset_px"
                        ]
                    ),
                    "marker_right_offset_px": (
                        result[
                            "marker_right_offset_px"
                        ]
                    ),
                    "fit_rms_px": result[
                        "rms_coordinate_error_px"
                    ],
                    "angle_coverage_deg": coverage,
                    "sample_count": len(samples),
                }

                OUTPUT.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                OUTPUT.write_text(
                    json.dumps(
                        output,
                        indent=2
                    ),
                    encoding="utf-8"
                )

                print(
                    "CALIBRATION SAVED:",
                    OUTPUT
                )

            elif key == ord("s"):
                if not stop():
                    fault = True
                    print("STOP FAILED - CUT POWER")

                ready_after = (
                    time.monotonic()
                    + SETTLE_SEC
                )

                print("MANUAL STOP")

            elif key in (ord("q"), 27):
                break

            if cv2.getWindowProperty(
                WINDOW,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                break

    finally:
        if not stop():
            print("CUT MOTOR POWER NOW")

        camera.release()
        cv2.destroyAllWindows()

        print("Calibration exited")


if __name__ == "__main__":
    main()
