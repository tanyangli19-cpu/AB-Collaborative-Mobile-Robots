"""Robot B: calibrate the actual magnet pickup center with servo at 134 degrees.

Run from project root: python calibrate_b_magnet_135.py
D = move servo to 134 degrees; wait for motion to finish
Space = freeze a stable frame; left click = mark physical center (3 times)
F = save magnet offsets into data/robot_b_geometry.json (rotation preserved)
R = clear clicks on frozen frame; Space = return to live view; H = move servo to 90 degrees; S = stop wheels; Q = quit

The script does NOT drive the wheels or energize the electromagnet.
"""

from collections import deque
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from vision.camera import open_camera
from vision.aruco_detector import ArucoRobotDetector
from control import robot_b_client
from b_single_block_geometry import (
    get_marker_corners, calculate_geometry, draw_geometry, point_tuple,
    ROBOT_NAMES, ROBOT_B_ID, MARKER_SIZE_MM,
)

from b_shared_w import w_zone, draw_w
from test_b_full_auto_handoff_v4_4_drop_optimized import detect_shared_markers

ROOT = Path(__file__).resolve().parent
GEOMETRY_FILE = ROOT / "data" / "robot_b_geometry.json"
BACKUP_FILE = ROOT / "data" / "robot_b_geometry_before_magnet_134.json"
WINDOW = "B MAGNET 134 - Click actual magnet center"
CAMERA_ID, WIDTH, HEIGHT, FPS = 1, 1280, 720, 30
SERVO_WAIT_SEC = 0.5
STATUS_INTERVAL_SEC = 0.25
SERVO_TIMEOUT_SEC = 7.0
MIN_RECOMMENDED_CLICKS = 3

calibration = None
current_geometry = None
samples = []
servo_at_pickup_requested = False
servo_ready_after = float("inf")
servo_confirmed = False
frozen_frame = None
frozen_geometry = None
clicks = []
pose_history = deque(maxlen=30)

def pickup_status():
    raw = robot_b_client.status()
    fields = dict(line.split("=", 1) for line in (raw or "").splitlines() if "=" in line)
    return (fields.get("LIFT_ANGLE") == "134" and fields.get("LIFT_TARGET") == "134"
            and fields.get("LIFT") == "STOP" and fields.get("MAGNET") == "OFF")

def ready_to_sample():
    return servo_at_pickup_requested and servo_confirmed and time.monotonic() >= servo_ready_after



def basis(g):
    return np.column_stack((np.asarray(g['forward']) * g['px_per_mm_forward'],
                            -np.asarray(g['right']) * g['px_per_mm_right']))


def project(g, offsets):
    return np.asarray(g['marker']) + basis(g) @ np.asarray(offsets)


def unproject(g, point):
    matrix = basis(g)
    if not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 5:
        raise ValueError('UNRELIABLE MARKER AXES')
    return np.linalg.solve(matrix, np.asarray(point, dtype=float) - g['marker'])


def reset_freeze():
    global frozen_frame, frozen_geometry
    frozen_frame = frozen_geometry = None
    samples.clear()
    clicks.clear()
    pose_history.clear()


def mouse_callback(event, x, y, flags, userdata):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    if not ready_to_sample() or frozen_geometry is None:
        print('WAIT FOR 134 READY, THEN SPACE TO FREEZE')
        return
    if not (0 <= x < WIDTH and 112 <= y < HEIGHT):
        print('CLICK OUTSIDE IMAGE / HUD')
        return
    try:
        f, l = unproject(frozen_geometry, (x, y))
    except (ValueError, np.linalg.LinAlgError) as exc:
        print(exc)
        return
    samples.append((float(f), float(l)))
    clicks.append((x, y))
    predicted = project(frozen_geometry, (f, l))
    error = np.linalg.norm(predicted - (x, y))
    print(f'MOUSE CLICK: ({x}, {y}) | PREDICTED: ({predicted[0]:.2f}, {predicted[1]:.2f}) | REPROJECTION ERROR: {error:.4f}px')
    print(f'MAGNET SAMPLE {len(samples)}: forward={f:.2f}mm left={l:.2f}mm')


def save_samples():
    if not ready_to_sample():
        print("SERVO NOT READY AT 134 DEGREES")
        return
    if not samples:
        print("NO MAGNET CLICKS; CLICK PHYSICAL CENTER FIRST")
        return
    if len(samples) < MIN_RECOMMENDED_CLICKS:
        print("NEED AT LEAST 3 CLICKS - NOT SAVED")
        return
    if not pickup_status() or current_geometry is None or frozen_geometry is None:
        print("STATUS OR MARKER NOT VALID - NOT SAVED")
        return
    if np.linalg.norm(np.asarray(current_geometry["marker"]) - frozen_geometry["marker"]) > 2 or np.dot(current_geometry["forward"], frozen_geometry["forward"]) < np.cos(np.deg2rad(1)):
        print("ROBOT POSE CHANGED - REFREEZE BEFORE SAVING")
        return
    values = np.asarray(samples, dtype=float)
    spread = np.ptp(values, axis=0)
    print(f'MAGNET SAMPLE RANGE: forward={spread[0]:.2f}mm left={spread[1]:.2f}mm')
    if np.max(spread) > 3.0:
        print('SAMPLE SPREAD > 3mm - NOT SAVED; PRESS R AND REPEAT')
        return
    mean_f, mean_l = values.mean(axis=0)
    data = json.loads(GEOMETRY_FILE.read_text(encoding="utf-8"))
    if data.get("aruco_id") != ROBOT_B_ID:
        raise ValueError("Wrong geometry file: expected B / ArUco ID 2")
    shutil.copy2(GEOMETRY_FILE, BACKUP_FILE)
    data["magnet_forward_mm"] = round(float(mean_f), 4)
    data["magnet_left_mm"] = round(float(mean_l), 4)
    data["magnet_reference_servo_deg"] = 134
    data["magnet_calibration_method"] = "frozen_frame_inverse_basis_134"
    data["magnet_calibration_samples"] = len(samples)
    data["magnet_calibration_spread_mm"] = spread.tolist()
    tmp = GEOMETRY_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(GEOMETRY_FILE)
    if calibration is not None:
        calibration.update(data)
    print("\nCALIBRATION SAVED:", GEOMETRY_FILE)
    print(f"134 DEGREE PICKUP: forward={mean_f:.2f}mm left={mean_l:.2f}mm")
    print("ROTATION CALIBRATION PRESERVED; BACKUP:", BACKUP_FILE)
    print("Next: press H to return to 90 degrees before navigation.")


def main():
    global calibration, current_geometry, servo_at_pickup_requested, servo_ready_after, servo_confirmed, frozen_frame, frozen_geometry
    next_status = 0.0
    requested_at = 0.0
    if not GEOMETRY_FILE.exists():
        raise FileNotFoundError(GEOMETRY_FILE)
    calibration = json.loads(GEOMETRY_FILE.read_text(encoding="utf-8"))
    if calibration.get("aruco_id") != ROBOT_B_ID:
        raise ValueError("Expected B robot / ArUco ID 2")

    zone = w_zone(WIDTH, HEIGHT)
    camera = open_camera(CAMERA_ID, WIDTH, HEIGHT, FPS)
    detector = ArucoRobotDetector(ROBOT_NAMES)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, mouse_callback)
    print("B MAGNET CALIBRATION | D: SERVO 134 | SPACE FREEZE | CLICK CENTER 3x")
    print("F: SAVE | R: RESET | H: SERVO 90 | S: STOP WHEELS | Q: QUIT")
    print("No wheel movement or magnet power commands. Remove blocks from under magnet.")
    try:
        if robot_b_client.stop() is not True:
            print("WHEEL STOP FAILED - CUT MOTOR POWER")
            return
        while True:
            ok, raw = camera.read()
            if not ok:
                print("CAMERA FAILED")
                break
            if raw.shape[:2] != (HEIGHT, WIDTH):
                print("CAMERA RESOLUTION CHANGED")
                break
            frame, marker_map = detect_shared_markers(raw, detector)
            draw_w(frame, zone)
            corners = marker_map.get(ROBOT_B_ID)
            current_geometry = calculate_geometry(corners, calibration) if corners is not None else None
            if current_geometry is not None:
                draw_geometry(frame, current_geometry)
                if calibration.get("magnet_reference_servo_deg") != 134:
                    cv2.putText(frame, "YELLOW MAGNET POINT IS ESTIMATE ONLY", (14, 145),
                                cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 165, 255), 2)
            now = time.monotonic()
            if servo_at_pickup_requested and now >= next_status:
                next_status = now + STATUS_INTERVAL_SEC
                valid = pickup_status()
                if valid and not servo_confirmed:
                    servo_ready_after = time.monotonic() + SERVO_WAIT_SEC
                elif not valid:
                    if servo_confirmed:
                        reset_freeze()
                    servo_ready_after = float('inf')
                servo_confirmed = valid
                if not valid and now - requested_at > SERVO_TIMEOUT_SEC:
                    servo_at_pickup_requested = False
                    reset_freeze()
                    print("134 STATUS TIMEOUT / MAGNET NOT OFF - INSPECT, PRESS D AGAIN")
            ready = ready_to_sample() and current_geometry is not None
            if ready:
                g = current_geometry
                pose_history.append((float(g['marker'][0]), float(g['marker'][1]),
                                     float(np.arctan2(g['forward'][1], g['forward'][0]))))
            else:
                pose_history.clear()
            if frozen_frame is not None:
                frame = frozen_frame.copy()
                for click in clicks:
                    cv2.drawMarker(frame, click, (0,255,0), cv2.MARKER_CROSS, 15, 2)
                if samples:
                    predicted = project(frozen_geometry, np.mean(samples, axis=0))
                    cv2.circle(frame, point_tuple(predicted), 11, (255,0,255), 2)
                    cv2.putText(frame, 'MEAN PREDICTED CENTER', (point_tuple(predicted)[0]+12, point_tuple(predicted)[1]+20), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,0,255), 2)
            status = 'FROZEN - CLICK' if frozen_frame is not None else ('READY - SPACE' if ready and len(pose_history)==30 else 'WAIT FOR 134 / 30 FRAMES')
            cv2.rectangle(frame, (0, 0), (min(WIDTH, 1110), 112), (30, 30, 30), -1)
            lines = [f"ROBOT B MAGNET 134 | {status} | CLICKS: {len(samples)}",
                     "SPACE FREEZE | CLICK 3x | F SAVE | R RESET",
                     "D 134deg | H 90deg | S STOP WHEELS | Q QUIT"]
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (14, 29+33*i), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break
            if key == 32:
                if frozen_frame is not None:
                    reset_freeze()
                    print('LIVE VIEW - PREVIOUS CLICKS CLEARED')
                elif ready and len(pose_history) == 30:
                    poses = np.asarray(pose_history)
                    angle_std = np.rad2deg(np.std(np.unwrap(poses[:,2])))
                    center_range = np.ptp(poses[:,:2], axis=0)
                    print(f'ARUCO ANGLE STD: {angle_std:.3f}deg | CENTER RANGE: {center_range} px')
                    if angle_std > 0.5 or max(center_range) > 2.0:
                        print('VISION UNSTABLE - KEEP STILL AND RETRY SPACE')
                    else:
                        frozen_frame = frame.copy()
                        frozen_geometry = {k: v.copy() if isinstance(v,np.ndarray) else v for k,v in current_geometry.items()}
                        print('FRAME FROZEN - CLICK ACTUAL CENTER')
                else:
                    print('WAIT FOR 30 VALID FRAMES')
            elif key in (ord('d'), ord('D')):
                servo_at_pickup_requested = False
                servo_confirmed = False
                reset_freeze()
                raw_status = robot_b_client.status() or ""
                if "MAGNET=OFF" not in raw_status.splitlines():
                    print("MAGNET MUST BE OFF BEFORE CALIBRATION")
                    continue
                if robot_b_client.lift_to_angle(134) is True:
                    reset_freeze()
                    servo_at_pickup_requested = True
                    servo_ready_after = float("inf")
                    requested_at = time.monotonic()
                    next_status = 0.0
                    print("SERVO TARGET 134 - WAIT FOR STATUS AND READY")
                else:
                    print("SERVO COMMAND FAILED")
            elif key in (ord('h'), ord('H')):
                servo_at_pickup_requested = False
                servo_confirmed = False
                reset_freeze()
                if robot_b_client.lift_home():
                    reset_freeze()
                    servo_at_pickup_requested = False
                    servo_ready_after = float('inf')
                    print("SERVO TARGET 90 - CALIBRATION CLICKS CLEARED")
            elif key in (ord('r'), ord('R')):
                samples.clear()
                clicks.clear()
                print("CLICKS RESET")
            elif key in (ord('f'), ord('F')):
                save_samples()
            elif key in (ord('s'), ord('S')):
                print("WHEEL STOP:", robot_b_client.stop())
    finally:
        try:
            robot_b_client.stop()
        except Exception:
            print("WHEEL STOP FAILED - CHECK POWER")
        camera.release()
        cv2.destroyAllWindows()
        print("CALIBRATION EXITED")


if __name__ == "__main__":
    main()
