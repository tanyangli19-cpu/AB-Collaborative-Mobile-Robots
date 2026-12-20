"""VISION ONLY. Click a safe B chassis waiting point P; press F to save.

This utility NEVER sends any motor commands. Coordinates are CAMERA PIXELS.
The waiting point is NOT the pickup point inside W; it must be outside W.
"""
import json
import math
from pathlib import Path

import cv2

from control.push_planner import w_zone
from vision.camera import open_camera
from vision.aruco_detector import ArucoRobotDetector

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT/'data'/'b_preposition_v2.json'
CAMERA_ID, WIDTH, HEIGHT, FPS = 1, 1280, 720, 30
selected = None


def mouse(event, x, y, flags, param):
    global selected
    if event == cv2.EVENT_LBUTTONDOWN:
        selected = [int(x), int(y)]
        print('Candidate B wait point P:', selected)


def main():
    global selected
    cfg = json.loads(CFG.read_text(encoding='utf-8'))
    selected = cfg.get('b_wait_point_px')
    camera = open_camera(CAMERA_ID, WIDTH, HEIGHT, FPS)
    marker_detector = ArucoRobotDetector({0: "Robot A", 2: "Robot B"})
    zone = w_zone(WIDTH, HEIGHT)
    window = 'Choose B Waiting Point P | LEFT CLICK, F SAVE, Q QUIT | VISION ONLY'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, mouse)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError('Camera unavailable')
            frame, robots = marker_detector.detect(frame)
            cx, cy, r = zone
            margin = float(cfg.get('w_path_margin_px', 125))
            cv2.circle(frame, (cx, cy), r, (0, 200, 0), 2)
            cv2.circle(frame, (cx, cy), int(r+margin), (0, 165, 255), 2)
            cv2.putText(frame,'W: circle / Orange: B forbidden waiting zone',
                        (15,35), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,255), 2)
            cv2.putText(frame,'P must also avoid A path and B path crossing W',
                        (15,65), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 2)
            if robots.get(0) is not None:
                ax,ay = robots[0]["x"],robots[0]["y"]
                cv2.putText(frame,"A ID0",(ax+12,ay+22),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,200,255),2)
            if robots.get(2) is not None:
                bx,by = robots[2]["x"],robots[2]["y"]
                cv2.putText(frame,"B ID2",(bx+12,by+22),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,0,255),2)
            if selected is not None:
                x,y = map(int,selected)
                cv2.circle(frame, (x,y), 9, (255,0,255), -1)
                cv2.putText(frame, 'P', (x+11,y+4), cv2.FONT_HERSHEY_SIMPLEX,.8,(255,0,255),2)
                d = math.hypot(x-cx,y-cy)
                allowed = d > r+margin and 115<x<1165 and 115<y<605
                cv2.putText(frame,f'P=({x},{y}) W distance={d:.1f}px '+
                            ('VALID BOUNDARY' if allowed else 'NOT SAFE'),
                            (15,100),cv2.FONT_HERSHEY_SIMPLEX,.55,
                            (0,255,0) if allowed else (0,0,255),2)
            cv2.imshow(window,frame)
            key = cv2.waitKey(1)&255
            if key in (ord('q'),27):
                break
            if key in (ord('f'),ord('F')) and selected is not None:
                x,y = map(int,selected)
                if not (math.hypot(x-cx,y-cy)>r+margin and 115<x<1165 and 115<y<605):
                    print('WAIT POINT NOT SAVED: unsafe W clearance / image boundary')
                    continue
                cfg['b_wait_point_px'] = [x,y]
                CFG.write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
                print('B WAIT POINT SAVED:',CFG,cfg['b_wait_point_px'])
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
