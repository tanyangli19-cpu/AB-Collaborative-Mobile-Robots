
"""
Stage 3.8.1
Multi-group detection and target selection.

VISUAL TEST ONLY - NO MOTOR COMMANDS.

1-9: manually select a red group
N: select nearest group to W center
Q: quit
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    CAMERA_ID,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    CAMERA_FPS,
)
from vision.camera import open_camera
from vision.block_detector import BlockDetector
from control.push_planner import (
    w_zone,
    block_inside_circle,
)


MIN_RED_AREA = 120
WINDOW = "Stage 3.8.1 - Multi Group Selector"


def detect_groups(mask, zone):
    """
    Detect disconnected red contours.
    Completed targets inside W are excluded
    from the unfinished list.
    """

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

        x, y, w, h = cv2.boundingRect(contour)

        moments = cv2.moments(contour)

        if moments["m00"] <= 0:
            continue

        center = (
            moments["m10"] / moments["m00"],
            moments["m01"] / moments["m00"]
        )

        inside = block_inside_circle(
            {"box": (x, y, w, h)},
            zone
        )

        groups.append({
            "center": center,
            "box": (x, y, w, h),
            "area": area,
            "inside": inside,
        })

    cx, cy, _ = zone

    # Stable visual ordering based on location,
    # not the arbitrary OpenCV contour order.
    groups.sort(
        key=lambda g: (
            round(g["center"][1] / 40),
            g["center"][0]
        )
    )

    for i, group in enumerate(groups):
        group["id"] = i + 1

        x, y = group["center"]

        group["distance_to_w"] = (
            (x - cx) ** 2 + (y - cy) ** 2
        ) ** 0.5

    return groups


def nearest_unfinished(groups):

    candidates = [
        group
        for group in groups
        if not group["inside"]
    ]

    if not candidates:
        return None

    return min(
        candidates,
        key=lambda g: g["distance_to_w"]
    )


def main():

    camera = open_camera(
        CAMERA_ID,
        FRAME_WIDTH,
        FRAME_HEIGHT,
        CAMERA_FPS
    )

    detector = BlockDetector()

    selected_id = None
    selection_anchor = None

    cv2.namedWindow(
        WINDOW,
        cv2.WINDOW_NORMAL
    )

    try:

        print("=== STAGE 3.8.1 ===")
        print("MULTI-GROUP VISUAL SELECTOR")
        print("NO MOTOR COMMANDS")
        print("1-9 SELECT | N NEAREST | Q QUIT")

        while True:

            ok, frame = camera.read()

            if not ok:
                print("CAMERA ERROR")
                break

            h, w = frame.shape[:2]

            zone = w_zone(w, h)

            _, _, mask = detector.detect(
                frame.copy()
            )

            groups = detect_groups(mask, zone)

            unfinished = [
                g for g in groups
                if not g["inside"]
            ]

            # Prefer spatially matching the selected
            # contour between frames. IDs are not
            # permanent tracking identifiers.
            selected = None

            if selection_anchor is not None:

                matches = [
                    g for g in unfinished
                    if (
                        (
                            g["center"][0]
                            - selection_anchor[0]
                        ) ** 2
                        +
                        (
                            g["center"][1]
                            - selection_anchor[1]
                        ) ** 2
                    ) ** 0.5 < 70
                ]

                if matches:
                    selected = min(
                        matches,
                        key=lambda g: (
                            (
                                g["center"][0]
                                - selection_anchor[0]
                            ) ** 2
                            +
                            (
                                g["center"][1]
                                - selection_anchor[1]
                            ) ** 2
                        )
                    )

                    selection_anchor = (
                        selected["center"]
                    )

            display = frame.copy()

            cx, cy, radius = zone

            cv2.circle(
                display,
                (cx, cy),
                radius,
                (0, 200, 0),
                3
            )

            cv2.putText(
                display,
                "W",
                (cx - 12, cy + 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 200, 0),
                2
            )

            for group in groups:

                x, y, bw, bh = group["box"]

                if group["inside"]:
                    color = (0, 190, 0)
                    label = f"{group['id']} DONE"

                elif group is selected:
                    color = (255, 0, 255)
                    label = f"{group['id']} SELECTED"

                else:
                    color = (0, 220, 255)
                    label = f"{group['id']} WAITING"

                cv2.rectangle(
                    display,
                    (x, y),
                    (x + bw, y + bh),
                    color,
                    2
                )

                cv2.putText(
                    display,
                    label,
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2
                )

            cv2.rectangle(
                display,
                (0, 0),
                (w, 85),
                (25, 25, 25),
                -1
            )

            lines = [
                (
                    f"TOTAL: {len(groups)}  "
                    f"WAITING: {len(unfinished)}  "
                    f"DONE: {len(groups)-len(unfinished)}"
                ),
                (
                    "1-9 SELECT | N NEAREST | "
                    "Q QUIT | NO MOTOR CONTROL"
                )
            ]

            for i, line in enumerate(lines):
                cv2.putText(
                    display,
                    line,
                    (12, 27 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

            cv2.imshow(WINDOW, display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if ord("1") <= key <= ord("9"):

                selected_id = key - ord("0")

                match = next(
                    (
                        g for g in unfinished
                        if g["id"] == selected_id
                    ),
                    None
                )

                if match is not None:
                    selected = match
                    selection_anchor = match["center"]

                    print(
                        "SELECTED GROUP:",
                        selected_id,
                        "CENTER:",
                        match["center"]
                    )
                else:
                    print(
                        "GROUP NOT AVAILABLE:",
                        selected_id
                    )

            elif key == ord("n"):

                selected = nearest_unfinished(
                    groups
                )

                if selected is not None:

                    selected_id = selected["id"]
                    selection_anchor = (
                        selected["center"]
                    )

                    print(
                        "NEAREST GROUP:",
                        selected_id,
                        "CENTER:",
                        selected["center"]
                    )
                else:
                    selected_id = None
                    selection_anchor = None
                    print("ALL GROUPS INSIDE W")

            if selected is None:
                selected_id = None

            if cv2.getWindowProperty(
                WINDOW,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("Stage 3.8.1 exited")


if __name__ == "__main__":
    main()
