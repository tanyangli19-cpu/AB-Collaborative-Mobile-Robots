
# test_zones.py
# Material Zone A + Handover Zone H
# Mouse-adjustable zones with persistent settings

import cv2
import json
from pathlib import Path

from config import (
    CAMERA_ID,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    CAMERA_FPS,
    ROBOT_NAMES
)

from vision.camera import open_camera
from vision.aruco_detector import ArucoRobotDetector
from vision.block_detector import BlockDetector


WINDOW = "Robot Task Zones"
CONFIG_FILE = Path("data/zones_rectangle.json")

# 已测得的推板工作点偏移，单位 mm
PUSHER_OFFSET_MM = 135.0

# 运行时区域坐标，格式 (x1, y1, x2, y2)
zones = {}
dragging = None
drag_start = None
frame_size = (FRAME_WIDTH, FRAME_HEIGHT)


def default_zones(w, h):
    return {
        "A": (
            int(w * 0.10), int(h * 0.20),
            int(w * 0.38), int(h * 0.80)
        ),
        "H": (
            int(w * 0.62), int(h * 0.20),
            int(w * 0.90), int(h * 0.80)
        )
    }


def normalize_rect(rect):
    x1, y1, x2, y2 = rect
    return (
        min(x1, x2),
        min(y1, y2),
        max(x1, x2),
        max(y1, y2)
    )


def save_zones():
    w, h = frame_size

    CONFIG_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # 使用比例坐标保存，适应分辨率改变
    data = {
        "version": 1,
        "pusher_offset_mm": PUSHER_OFFSET_MM,
        "zones": {}
    }

    for name, rect in zones.items():
        data["zones"][name] = [
            rect[0] / w,
            rect[1] / h,
            rect[2] / w,
            rect[3] / h
        ]

    CONFIG_FILE.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )

    print(f"Zones saved: {CONFIG_FILE}")


def load_zones(w, h):
    if not CONFIG_FILE.exists():
        return default_zones(w, h)

    try:
        data = json.loads(
            CONFIG_FILE.read_text(
                encoding="utf-8"
            )
        )

        loaded = {}

        for name in ("A", "H"):
            values = data["zones"][name]

            if (
                len(values) != 4
                or not all(
                    isinstance(v, (int, float))
                    and 0 <= v <= 1
                    for v in values
                )
            ):
                raise ValueError("Invalid zone coordinates")

            rect = normalize_rect((
                int(values[0] * w),
                int(values[1] * h),
                int(values[2] * w),
                int(values[3] * h)
            ))

            if (
                rect[2] - rect[0] < 20
                or rect[3] - rect[1] < 20
            ):
                raise ValueError("Zone too small")

            loaded[name] = rect

        print("Saved zones loaded")
        return loaded

    except (ValueError, KeyError, TypeError,
            json.JSONDecodeError, OSError):
        print("Invalid zone file: using defaults")
        return default_zones(w, h)


def on_mouse(event, x, y, flags, userdata):
    global dragging, drag_start

    w, h = frame_size
    x = max(0, min(w - 1, x))
    y = max(0, min(h - 1, y))

    if event == cv2.EVENT_LBUTTONDOWN:
        dragging = "A"
        drag_start = (x, y)

    elif event == cv2.EVENT_RBUTTONDOWN:
        dragging = "H"
        drag_start = (x, y)

    elif (
        event == cv2.EVENT_MOUSEMOVE
        and dragging is not None
    ):
        zones[dragging] = normalize_rect((
            drag_start[0],
            drag_start[1],
            x, y
        ))

    elif event in (
        cv2.EVENT_LBUTTONUP,
        cv2.EVENT_RBUTTONUP
    ):
        expected = (
            cv2.EVENT_LBUTTONUP
            if dragging == "A"
            else cv2.EVENT_RBUTTONUP
        )

        if dragging is not None and event == expected:

            rect = normalize_rect((
                drag_start[0],
                drag_start[1],
                x, y
            ))

            if (
                rect[2] - rect[0] >= 20
                and rect[3] - rect[1] >= 20
            ):
                zones[dragging] = rect
                print(f"Zone {dragging}: {rect}")
            else:
                print("Drag a larger rectangle")

            dragging = None
            drag_start = None


def block_inside(block, rect):
    # 必须整个检测框位于区域内部
    x, y, w, h = block["bbox"]
    x1, y1, x2, y2 = rect

    return (
        x >= x1
        and y >= y1
        and x + w <= x2
        and y + h <= y2
    )


def draw_zone(frame, name, rect, color):
    x1, y1, x2, y2 = rect

    cv2.rectangle(
        frame, (x1, y1), (x2, y2),
        color, 2
    )

    label = (
        "A - MATERIAL"
        if name == "A"
        else "H - HANDOVER"
    )

    cv2.putText(
        frame, label,
        (x1 + 5, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, color, 2
    )


def main():
    global zones, frame_size

    camera = open_camera(
        CAMERA_ID,
        FRAME_WIDTH,
        FRAME_HEIGHT,
        CAMERA_FPS
    )

    robot_detector = ArucoRobotDetector(
        ROBOT_NAMES
    )
    block_detector = BlockDetector()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    print("Left drag: Material zone A")
    print("Right drag: Handover zone H")
    print("S: Save zones")
    print("R: Reset zones")
    print("Q / ESC: Exit")

    try:
        while True:
            ok, frame = camera.read()

            if not ok:
                print("Camera error")
                break

            h, w = frame.shape[:2]

            if not zones:
                frame_size = (w, h)
                zones = load_zones(w, h)
                cv2.setMouseCallback(
                    WINDOW, on_mouse
                )

            # 识别机器人和红色木块
            frame, robots = robot_detector.detect(
                frame
            )

            frame, blocks, mask = (
                block_detector.detect(frame)
            )

            draw_zone(
                frame, "A", zones["A"],
                (255, 180, 0)
            )

            draw_zone(
                frame, "H", zones["H"],
                (0, 200, 0)
            )

            # 木块状态判定
            if len(blocks) == 0:
                status = "BLOCK NOT CONFIRMED"

            else:
                block = blocks[0]

                in_a = block_inside(
                    block, zones["A"]
                )

                in_h = block_inside(
                    block, zones["H"]
                )

                if in_h:
                    status = "BLOCK IN H - SUCCESS"

                elif in_a:
                    status = "BLOCK IN A"

                else:
                    status = "BLOCK OUTSIDE ZONES"

            cv2.putText(
                frame,
                status,
                (20, h - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                save_zones()

            elif key == ord("r"):
                zones = default_zones(w, h)
                block_detector.reset_tracking()
                print("Zones reset")

            elif key == ord("q") or key == 27:
                break

            try:
                if cv2.getWindowProperty(
                    WINDOW,
                    cv2.WND_PROP_VISIBLE
                ) < 1:
                    break
            except cv2.error:
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Zone test finished")


if __name__ == "__main__":
    main()
