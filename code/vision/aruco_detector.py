
# vision/aruco_detector.py
# ArUco detection - improved stability
# Compatible with existing multi-robot project

import cv2
import numpy as np


class ArucoRobotDetector:

    def __init__(self, robot_names):
        self.robot_names = robot_names

        # Permanent dictionary:
        # ID 0 = Push robot A
        # ID 1 = Gripper robot B
        # ID 2 = Magnetic robot C
        dictionary = cv2.aruco.getPredefinedDictionary(
            cv2.aruco.DICT_4X4_50
        )

        parameters = cv2.aruco.DetectorParameters()

        # 1. Wider adaptive threshold range
        # Helps under uneven lighting.
        parameters.adaptiveThreshWinSizeMin = 3
        parameters.adaptiveThreshWinSizeMax = 53
        parameters.adaptiveThreshWinSizeStep = 5

        # 2. Allow smaller markers in the image
        parameters.minMarkerPerimeterRate = 0.015

        # 3. Subpixel corner refinement
        parameters.cornerRefinementMethod = (
            cv2.aruco.CORNER_REFINE_SUBPIX
        )

        parameters.cornerRefinementWinSize = 5
        parameters.cornerRefinementMaxIterations = 30
        parameters.cornerRefinementMinAccuracy = 0.05

        # 4. Keep default decoding and error-correction
        # settings to avoid introducing false positives.
        self.detector = cv2.aruco.ArucoDetector(
            dictionary,
            parameters
        )

    def detect(self, frame):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        corners, ids, _ = self.detector.detectMarkers(
            gray
        )

        robots = {}

        if ids is None:
            return frame, robots

        cv2.aruco.drawDetectedMarkers(
            frame,
            corners,
            ids
        )

        for marker_corners, marker_id in zip(
            corners,
            ids.flatten()
        ):

            marker_id = int(marker_id)

            if marker_id not in self.robot_names:
                continue

            points = marker_corners.reshape(4, 2)

            # Marker center
            center = points.mean(axis=0)

            cx = int(center[0])
            cy = int(center[1])

            # Midpoint of the marker's top edge
            top_center = (
                points[0] + points[1]
            ) / 2

            # Heading from marker center to top edge
            direction = top_center - center

            angle = np.degrees(
                np.arctan2(
                    direction[1],
                    direction[0]
                )
            )

            name = self.robot_names[marker_id]

            robots[marker_id] = {
                "name": name,
                "x": cx,
                "y": cy,
                "angle": round(float(angle), 1)
            }

            # Marker center
            cv2.circle(
                frame,
                (cx, cy),
                5,
                (0, 0, 255),
                -1
            )

            # Heading arrow
            arrow_end = (
                int(top_center[0]),
                int(top_center[1])
            )

            cv2.arrowedLine(
                frame,
                (cx, cy),
                arrow_end,
                (0, 255, 0),
                2,
                tipLength=0.3
            )

            # Label
            label = (
                f"{name} "
                f"({cx},{cy}) "
                f"{angle:.1f} deg"
            )

            cv2.putText(
                frame,
                label,
                (cx - 30, cy - 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 0, 0),
                2
            )

        return frame, robots
