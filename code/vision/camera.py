"""Shared camera startup. Optional fixed focus via ROBOT_CAMERA_FOCUS."""
import os
import time
import cv2


def open_camera(camera_id, width, height, fps=30):
    focus = os.environ.get('ROBOT_CAMERA_FOCUS', '').strip()
    fixed = float(focus) if focus else None
    if fixed is not None and not (0 <= fixed <= 1000):
        raise ValueError('ROBOT_CAMERA_FOCUS must be a nonnegative camera-driver focus value <= 1000')
    camera = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(camera_id)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError('Cannot open camera')
    try:
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        camera.set(cv2.CAP_PROP_FPS, fps)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if fixed is not None:
            af_ok = camera.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            focus_ok = camera.set(cv2.CAP_PROP_FOCUS, fixed)
            print('Manual focus requested:', fixed, '| autofocus set:', af_ok, '| focus set:', focus_ok)
            if not (af_ok and focus_ok):
                raise RuntimeError('Camera driver refused fixed focus; unset ROBOT_CAMERA_FOCUS and inspect')
        # Read and discard startup frames so exposure/focus can settle before any task.
        deadline = time.monotonic() + 2.0
        valid = 0
        while time.monotonic() < deadline:
            ok, raw = camera.read()
            if ok and raw is not None and raw.shape[:2] == (height, width):
                valid += 1
            else:
                time.sleep(0.02)
        if valid < 3:
            raise RuntimeError('Camera warmup failed or unexpected resolution')
        print('Camera connected | warmup frames:', valid)
        print('Resolution:', camera.get(cv2.CAP_PROP_FRAME_WIDTH), 'x', camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print('FPS:', camera.get(cv2.CAP_PROP_FPS))
        print('Autofocus reported:', camera.get(cv2.CAP_PROP_AUTOFOCUS))
        print('Focus reported:', camera.get(cv2.CAP_PROP_FOCUS))
        return camera
    except BaseException:
        camera.release()
        raise
