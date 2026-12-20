"""Central circular workspace editor (vision-only, no robot motor commands).

Run from project root: python -m test_zones
Left drag: set W center and radius | S: save | R: reset | Q/Esc: exit
"""
import cv2
import json
import math
from pathlib import Path

from config import CAMERA_ID, FRAME_WIDTH, FRAME_HEIGHT, CAMERA_FPS, ROBOT_NAMES
from vision.camera import open_camera
from vision.aruco_detector import ArucoRobotDetector
from vision.block_detector import BlockDetector

WINDOW = "Robot Central Workspace W"
ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "data" / "zones_circle.json"
PUSHER_OFFSET_MM = 135.0  # Retain existing saved calibration metadata.

workspace = None  # (cx, cy, radius) in image pixels
frame_size = (FRAME_WIDTH, FRAME_HEIGHT)
drag_start = None


def default_workspace(w, h):
    return (int(w * 0.50), int(h * 0.50), int(min(w, h) * 0.22))


def valid_workspace(circle, w, h):
    if not circle:
        return False
    cx, cy, radius = circle
    # The full circle must fit inside the camera image.
    return (radius >= 25 and radius <= min(cx, cy, w - 1 - cx, h - 1 - cy))


def load_workspace(w, h):
    if not CONFIG_FILE.exists():
        return default_workspace(w, h)
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        spec = data["workspace"]
        if spec.get("shape") != "circle":
            raise ValueError("Not a circular workspace")
        values = [float(spec[k]) for k in ("cx", "cy", "radius")]
        if not all(math.isfinite(x) for x in values):
            raise ValueError("Non-finite coordinates")
        cx = round(values[0] * w)
        cy = round(values[1] * h)
        radius = round(values[2] * min(w, h))
        circle = (cx, cy, radius)
        if not valid_workspace(circle, w, h):
            raise ValueError("Workspace outside image or too small")
        print("Circular workspace loaded:", circle)
        return circle
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        print("No valid circular workspace saved; using default:", exc)
        return default_workspace(w, h)


def save_workspace():
    w, h = frame_size
    if not valid_workspace(workspace, w, h):
        print("SAVE DENIED: Circle must fit fully inside image and radius >= 25px")
        return
    cx, cy, radius = workspace
    data = {
        "version": 2,
        "pusher_offset_mm": PUSHER_OFFSET_MM,
        "workspace": {
            "shape": "circle",
            "cx": round(cx / w, 6),
            "cy": round(cy / h, 6),
            "radius": round(radius / min(w, h), 6),
        },
    }
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    # Back up the old circular workspace file before changing its schema.
    if CONFIG_FILE.exists():
        backup = CONFIG_FILE.with_name("zones_circle_before.json")
        if not backup.exists():
            backup.write_bytes(CONFIG_FILE.read_bytes())
            print("Previous zone settings backed up to:", backup)
    CONFIG_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("Workspace saved:", CONFIG_FILE, "pixels:", workspace)
    print("NOTE: existing push planner still needs updating to use circular W")


def on_mouse(event, x, y, flags, userdata):
    global workspace, drag_start
    w, h = frame_size
    x = max(0, min(w - 1, x))
    y = max(0, min(h - 1, y))
    if event == cv2.EVENT_LBUTTONDOWN:
        drag_start = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and drag_start is not None:
        cx, cy = drag_start
        radius = round(math.hypot(x - cx, y - cy))
        radius = min(radius, cx, cy, w - 1 - cx, h - 1 - cy)
        workspace = (cx, cy, max(0, radius))
    elif event == cv2.EVENT_LBUTTONUP and drag_start is not None:
        cx, cy = drag_start
        radius = round(math.hypot(x - cx, y - cy))
        radius = min(radius, cx, cy, w - 1 - cx, h - 1 - cy)
        candidate = (cx, cy, max(0, radius))
        if valid_workspace(candidate, w, h):
            workspace = candidate
            print("Workspace W:", workspace)
        else:
            print("Circle too small or outside image; drag again")
            if workspace is None or not valid_workspace(workspace, w, h):
                workspace = default_workspace(w, h)
        drag_start = None


def bbox_inside_circle(bbox, circle, margin=5):
    """Require the entire axis-aligned bounding box inside W with clearance."""
    x, y, bw, bh = bbox
    cx, cy, r = circle
    r = r - margin
    if r <= 0:
        return False
    corners = ((x, y), (x + bw, y), (x, y + bh), (x + bw, y + bh))
    return all((px - cx) ** 2 + (py - cy) ** 2 <= r ** 2 for px, py in corners)


def bbox_of(block):
    """Match the existing BlockDetector output used by the original test_zones.py."""
    if isinstance(block, dict):
        raw = block.get("bbox")
        if raw is not None and len(raw) == 4:
            return tuple(map(int, raw))
    return None


def main():
    global workspace, frame_size
    camera = open_camera(CAMERA_ID, FRAME_WIDTH, FRAME_HEIGHT, CAMERA_FPS)
    robot_detector = ArucoRobotDetector(ROBOT_NAMES)
    block_detector = BlockDetector()
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print("LEFT DRAG: draw circular workspace W | S: save | R: reset | Q: quit")
    print("VISION TEST ONLY - no motor commands")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Camera error")
                break
            h, w = frame.shape[:2]
            if workspace is None:
                frame_size = (w, h)
                workspace = load_workspace(w, h)
            elif frame_size != (w, h):
                print("Camera resolution changed; reset workspace")
                frame_size = (w, h)
                workspace = default_workspace(w, h)
            frame, robots = robot_detector.detect(frame)
            frame, blocks, mask = block_detector.detect(frame)

            cx, cy, radius = workspace
            cv2.circle(frame, (cx, cy), radius, (0, 200, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 200, 0), -1)
            cv2.putText(frame, "W - SHARED WORKSPACE", (max(8, cx - 110), max(22, cy - radius - 9)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)
            inside_count, outside_count = 0, 0
            for block in blocks:
                box = bbox_of(block)
                if box is None:
                    continue
                inside = bbox_inside_circle(box, workspace)
                inside_count += int(inside)
                outside_count += int(not inside)
                x, y, bw, bh = box
                color = (0, 200, 0) if inside else (0, 180, 255)
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
            text_lines = [
                f"W CENTER: ({cx}, {cy}) | RADIUS: {radius}px",
                f"VISIBLE RED CONTOURS: INSIDE {inside_count} | OUTSIDE {outside_count}",
                "LEFT DRAG W | S SAVE | R RESET | Q EXIT | NO MOTOR CONTROL",
            ]
            cv2.rectangle(frame, (0, 0), (w, 88), (24, 24, 24), -1)
            for i, line in enumerate(text_lines):
                cv2.putText(frame, line, (10, 22 + i * 28), cv2.FONT_HERSHEY_SIMPLEX,
                            0.54, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                save_workspace()
            elif key == ord("r"):
                workspace = default_workspace(w, h)
                if hasattr(block_detector, "reset_tracking"):
                    block_detector.reset_tracking()
                print("Workspace reset (press S to save)")
            elif key in (ord("q"), 27):
                break
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Circular workspace test exited")


if __name__ == "__main__":
    main()
