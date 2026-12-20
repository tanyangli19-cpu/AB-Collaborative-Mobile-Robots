
# tasks/test_b_vision.py
# Robot B Vision Test V2
# Same multi-group red detection method as Robot A Stage 3.12.9
# Vision only - NO motor commands

import cv2
import numpy as np

from vision.camera import open_camera
from vision.aruco_detector import ArucoRobotDetector
from vision.block_detector import BlockDetector


# ===== CAMERA SETTINGS =====
# Keep the settings that worked in your previous test
CAMERA_ID = 1
WIDTH = 1280
HEIGHT = 720
FPS = 30

# ===== ROBOT IDS =====
ROBOT_NAMES = {
    0: "Push Robot A",
    1: "Gripper Robot",
    2: "Magnetic Robot B",
}

ROBOT_B_ID = 2

# Same minimum red contour area as Stage 3.12.9
MIN_RED_AREA = 120


# ===== MULTI-GROUP RED DETECTION =====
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
            "contour": contour,
            "box": (x, y, w, h),
            "center": (cx, cy),
            "area": area,
        })

    # Stable display order: left to right
    groups.sort(key=lambda g: g["center"][0])

    return groups


# ===== DRAW ALL RED GROUPS =====
def draw_groups(frame, groups):
    for index, group in enumerate(groups, start=1):
        x, y, w, h = group["box"]
        cx, cy = group["center"]

        # Green bounding box
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Center point
        cv2.circle(
            frame,
            (int(cx), int(cy)),
            5,
            (0, 255, 255),
            -1
        )

        label = (
            f"GROUP {index} "
            f"({int(cx)},{int(cy)})"
        )

        cv2.putText(
            frame,
            label,
            (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )


# ===== MAIN =====
def main():
    camera = open_camera(
        CAMERA_ID,
        WIDTH,
        HEIGHT,
        FPS
    )

    aruco_detector = ArucoRobotDetector(
        ROBOT_NAMES
    )

    block_detector = BlockDetector()

    cv2.namedWindow(
        "Robot B Vision V2",
        cv2.WINDOW_NORMAL
    )

    show_mask = False
    frame_count = 0

    print("================================")
    print("ROBOT B VISION TEST V2")
    print("Multi-group detection enabled")
    print("Robot A: ArUco ID 0")
    print("Robot B: ArUco ID 2")
    print("Q = Quit")
    print("M = Toggle red mask")
    print("NO MOTOR CONTROL")
    print("================================")

    try:
        while True:
            ok, raw = camera.read()

            if not ok:
                print("CAMERA READ FAILED")
                break

            # 1. Detect ArUco on a separate image
            frame, robots = aruco_detector.detect(
                raw.copy()
            )

            # 2. Obtain full red mask
            # Ignore BlockDetector's single-target output
            _, _, mask = block_detector.detect(
                raw.copy()
            )

            # 3. Detect ALL red groups
            groups = detect_red_groups(mask)

            # 4. Draw all groups
            draw_groups(frame, groups)

            # 5. Display B robot information
            robot_b = robots.get(ROBOT_B_ID)

            if robot_b is not None:
                b_status = (
                    f"B FOUND | "
                    f"X={robot_b['x']} "
                    f"Y={robot_b['y']} "
                    f"ANGLE={robot_b['angle']:.1f}"
                )
                status_color = (0, 255, 0)
            else:
                b_status = "B NOT DETECTED"
                status_color = (0, 0, 255)

            # Top status panel
            cv2.rectangle(
                frame,
                (0, 0),
                (680, 90),
                (35, 35, 35),
                -1
            )

            cv2.putText(
                frame,
                f"RED GROUPS: {len(groups)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                b_status,
                (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                status_color,
                2
            )

            # Print summary every 60 frames
            frame_count += 1

            if frame_count % 60 == 0:
                print(
                    f"Red groups: {len(groups)} "
                    f"| B visible: {robot_b is not None}"
                )

                for i, group in enumerate(groups, 1):
                    cx, cy = group["center"]
                    print(
                        f"  Group {i}: "
                        f"({cx:.0f}, {cy:.0f}) "
                        f"area={group['area']:.0f}"
                    )

            cv2.imshow(
                "Robot B Vision V2",
                frame
            )

            if show_mask:
                cv2.imshow("Red Mask", mask)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("m"):
                show_mask = not show_mask

                if not show_mask:
                    cv2.destroyWindow("Red Mask")

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Robot B vision test stopped")


if __name__ == "__main__":
    main()
