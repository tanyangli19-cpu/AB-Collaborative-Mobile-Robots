
"""
Robot B Pickup Geometry Test V3

Vision only:
- Detect ArUco ID 2
- Detect all red block groups
- Show marker center (RED)
- Show calibrated chassis rotation center (GREEN)
- Show predicted magnet pickup center (YELLOW)

Q: Quit
M: Toggle red mask
P: Print current geometry

No motor, servo, or magnet commands.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np

from vision.camera import open_camera
from vision.aruco_detector import ArucoRobotDetector
from vision.block_detector import BlockDetector


# ===== SETTINGS =====

ROOT = Path(__file__).resolve().parent

CAMERA_ID = 1
WIDTH = 1280
HEIGHT = 720
FPS = 30

ROBOT_NAMES = {
    0: "Push Robot A",
    1: "Gripper Robot",
    2: "Magnetic Robot B",
}

ROBOT_B_ID = 2

MARKER_SIZE_MM = 45.0

# Measured relative to ArUco center
MAGNET_FORWARD_MM = 195.0  # fallback before 135-degree calibration
MAGNET_LEFT_MM = 30.0  # fallback before 135-degree calibration

MIN_RED_AREA = 120

GEOMETRY_FILE = ROOT / "data" / "robot_b_geometry.json"


# ===== ARUCO CORNER DETECTION =====

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

if hasattr(cv2.aruco, "ArucoDetector"):
    aruco_corner_detector = cv2.aruco.ArucoDetector(
        ARUCO_DICT
    )
else:
    aruco_corner_detector = None


def get_marker_corners(frame, target_id=2):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if aruco_corner_detector is not None:
        corners, ids, _ = aruco_corner_detector.detectMarkers(
            gray
        )
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(
            gray, ARUCO_DICT
        )

    if ids is None:
        return None

    for index, marker_id in enumerate(ids.flatten()):
        if int(marker_id) == target_id:
            return corners[index].reshape(4, 2).astype(float)

    return None


# ===== RED GROUP DETECTION =====

def detect_red_groups(mask):
    binary = np.uint8(mask > 0) * 255

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    groups = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < MIN_RED_AREA:
            continue

        moments = cv2.moments(contour)

        if moments["m00"] <= 0:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        groups.append({
            "box": (x, y, w, h),
            "center": (cx, cy),
            "area": area,
        })

    groups.sort(key=lambda g: g["center"][0])

    return groups


def draw_groups(frame, groups):
    for index, group in enumerate(groups, 1):
        x, y, w, h = group["box"]
        cx, cy = group["center"]

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.circle(
            frame,
            (int(cx), int(cy)),
            4,
            (0, 255, 255),
            -1
        )

        cv2.putText(
            frame,
            f"GROUP {index}",
            (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )


# ===== GEOMETRY =====

def unit(vector):
    length = float(np.linalg.norm(vector))

    if length < 1e-6:
        return None

    return vector / length


def calculate_geometry(corners, calibration):
    """
    OpenCV ArUco corners:
    0 = top-left
    1 = top-right
    2 = bottom-right
    3 = bottom-left

    Marker top points toward robot forward.
    """

    tl, tr, br, bl = corners

    marker_center = np.mean(corners, axis=0)

    top_mid = (tl + tr) / 2.0
    bottom_mid = (bl + br) / 2.0

    left_mid = (tl + bl) / 2.0
    right_mid = (tr + br) / 2.0

    # Local robot axes in camera pixels
    forward = unit(top_mid - bottom_mid)
    right = unit(right_mid - left_mid)

    if forward is None or right is None:
        return None

    # Marker dimensions measured in image
    marker_width_px = (
        np.linalg.norm(tr - tl)
        + np.linalg.norm(br - bl)
    ) / 2.0

    marker_height_px = (
        np.linalg.norm(bl - tl)
        + np.linalg.norm(br - tr)
    ) / 2.0

    px_per_mm_right = marker_width_px / MARKER_SIZE_MM
    px_per_mm_forward = marker_height_px / MARKER_SIZE_MM

    # Fitted marker offset relative to chassis center
    marker_f = calibration["marker_forward_offset_px"]
    marker_r = calibration["marker_right_offset_px"]

    # Chassis center = marker - marker offset
    rotation_center = (
        marker_center
        - marker_f * forward
        - marker_r * right
    )

    # Actual 135-degree magnet pickup point, calibrated by camera clicks.
    # Before calibration, the legacy estimates are used for display ONLY.
    if calibration.get("magnet_reference_servo_deg") == 137:
        magnet_forward_mm = float(calibration["magnet_forward_mm"])
        magnet_left_mm = float(calibration["magnet_left_mm"])
    else:
        # Do not mistake a previous 138-degree calibration for a 135-degree one.
        magnet_forward_mm = MAGNET_FORWARD_MM
        magnet_left_mm = MAGNET_LEFT_MM
    magnet_center = (
        marker_center
        + magnet_forward_mm * px_per_mm_forward * forward
        - magnet_left_mm * px_per_mm_right * right
    )

    return {
        "marker": marker_center,
        "rotation": rotation_center,
        "magnet": magnet_center,
        "forward": forward,
        "right": right,
        "px_per_mm_forward": px_per_mm_forward,
        "px_per_mm_right": px_per_mm_right,
        "marker_width_px": marker_width_px,
        "marker_height_px": marker_height_px,
    }


# ===== DRAWING =====

def point_tuple(p):
    return (int(round(p[0])), int(round(p[1])))


def draw_point(frame, point, color, label):
    p = point_tuple(point)

    cv2.circle(frame, p, 8, color, -1)
    cv2.circle(frame, p, 10, (255, 255, 255), 1)

    cv2.putText(
        frame,
        label,
        (p[0] + 14, p[1] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2
    )


def draw_geometry(frame, geometry):
    marker = geometry["marker"]
    rotation = geometry["rotation"]
    magnet = geometry["magnet"]

    cv2.line(
        frame,
        point_tuple(marker),
        point_tuple(rotation),
        (0, 200, 0),
        2
    )

    cv2.line(
        frame,
        point_tuple(rotation),
        point_tuple(magnet),
        (0, 200, 255),
        2
    )

    draw_point(
        frame, marker,
        (0, 0, 255),
        "ARUCO"
    )

    draw_point(
        frame, rotation,
        (0, 255, 0),
        "ROTATION"
    )

    draw_point(
        frame, magnet,
        (0, 255, 255),
        "MAGNET PICKUP"
    )

    # Show forward direction
    arrow_end = marker + geometry["forward"] * 55

    cv2.arrowedLine(
        frame,
        point_tuple(marker),
        point_tuple(arrow_end),
        (255, 180, 0),
        2,
        tipLength=0.25
    )


# ===== MAIN =====

def main():
    if not GEOMETRY_FILE.exists():
        raise FileNotFoundError(
            f"Missing calibration file: {GEOMETRY_FILE}"
        )

    calibration = json.loads(
        GEOMETRY_FILE.read_text(encoding="utf-8")
    )

    if calibration.get("aruco_id") != ROBOT_B_ID:
        raise ValueError(
            "Calibration file is not for Robot B / ID 2"
        )

    print("================================")
    print("ROBOT B PICKUP GEOMETRY TEST")
    print("ArUco ID: 2")
    print("Marker size: 45 mm")
    if calibration.get("magnet_reference_servo_deg") == 135:
        print("Magnet pickup at 135 deg: forward=", calibration["magnet_forward_mm"],
              "mm, left=", calibration["magnet_left_mm"], "mm")
    else:
        print("WARNING: 135 DEGREE MAGNET PICKUP NOT CALIBRATED; YELLOW POINT IS ESTIMATE ONLY")
        print("Fallback: 195 mm forward, 30 mm left")
    print("Q: Quit | M: Mask | P: Print geometry")
    print("VISION ONLY - NO MOTOR CONTROL")
    print("================================")

    camera = open_camera(
        CAMERA_ID, WIDTH, HEIGHT, FPS
    )

    aruco_detector = ArucoRobotDetector(
        ROBOT_NAMES
    )

    block_detector = BlockDetector()

    window = "Robot B Pickup Geometry V3"

    cv2.namedWindow(
        window,
        cv2.WINDOW_AUTOSIZE
    )

    show_mask = False
    current_geometry = None

    try:
        while True:
            ok, raw = camera.read()

            if not ok:
                print("CAMERA READ FAILED")
                break

            # Existing ArUco visualisation
            frame, robots = aruco_detector.detect(
                raw.copy()
            )

            # Existing multi-group red detection
            _, _, mask = block_detector.detect(
                raw.copy()
            )

            groups = detect_red_groups(mask)
            draw_groups(frame, groups)

            # Additional ArUco corner detection
            corners = get_marker_corners(
                raw, ROBOT_B_ID
            )

            current_geometry = None

            if corners is not None:
                current_geometry = calculate_geometry(
                    corners, calibration
                )

                if current_geometry is not None:
                    draw_geometry(
                        frame, current_geometry
                    )

            # Status panel
            cv2.rectangle(
                frame,
                (0, 0),
                (900, 112),
                (35, 35, 35),
                -1
            )

            status = (
                "B FOUND"
                if current_geometry is not None
                else "B NOT DETECTED"
            )

            lines = [
                f"ROBOT B | {status} | RED GROUPS: {len(groups)}",
                "RED: ARUCO | GREEN: ROTATION | YELLOW: MAGNET",
                "Q: QUIT | M: RED MASK | P: PRINT GEOMETRY",
            ]

            for i, line in enumerate(lines):
                cv2.putText(
                    frame,
                    line,
                    (15, 30 + 33 * i),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

            cv2.imshow(window, frame)

            if show_mask:
                cv2.imshow("Red Mask", mask)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("m"):
                show_mask = not show_mask

                if not show_mask:
                    cv2.destroyWindow("Red Mask")

            elif key == ord("p"):
                if current_geometry is None:
                    print("B MARKER NOT FOUND")
                    continue

                g = current_geometry

                print("\n=== B GEOMETRY ===")

                print(
                    "Marker:",
                    point_tuple(g["marker"])
                )

                print(
                    "Rotation center:",
                    point_tuple(g["rotation"])
                )

                print(
                    "Magnet pickup:",
                    point_tuple(g["magnet"])
                )

                print(
                    "Marker width:",
                    round(g["marker_width_px"], 2),
                    "px"
                )

                print(
                    "Marker height:",
                    round(g["marker_height_px"], 2),
                    "px"
                )

                print(
                    "Scale forward:",
                    round(g["px_per_mm_forward"], 4),
                    "px/mm"
                )

                print(
                    "Scale right:",
                    round(g["px_per_mm_right"], 4),
                    "px/mm"
                )

                if groups:
                    magnet = g["magnet"]

                    nearest = min(
                        groups,
                        key=lambda group: np.linalg.norm(
                            np.asarray(group["center"])
                            - magnet
                        )
                    )

                    distance = float(
                        np.linalg.norm(
                            np.asarray(nearest["center"])
                            - magnet
                        )
                    )

                    print(
                        "Nearest red center error:",
                        round(distance, 1),
                        "px"
                    )

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("B pickup geometry test stopped")


if __name__ == "__main__":
    main()
