
# vision/block_detector.py
# Red Block Detection V3
# HSV + Shape + Temporal Filtering

import cv2
import numpy as np
import math


class BlockDetector:

    def __init__(self):

        # ===== 1. HSV 红色范围 =====

        self.lower_red1 = np.array([0, 110, 70])
        self.upper_red1 = np.array([10, 255, 255])

        self.lower_red2 = np.array([170, 110, 70])
        self.upper_red2 = np.array([179, 255, 255])

        # ===== 2. 面积与形状过滤 =====

        self.min_area_ratio = 0.00015
        self.max_area_ratio = 0.015

        self.min_aspect_ratio = 0.40
        self.max_aspect_ratio = 2.50

        self.max_width_ratio = 0.14
        self.max_height_ratio = 0.14

        self.min_fill_ratio = 0.45

        self.kernel = np.ones((3, 3), np.uint8)

        # ===== 3. 时间稳定性过滤 =====

        # 连续检测 5 帧才确认木块
        self.confirm_frames = 5

        # 允许位置变化的最大像素距离
        self.max_movement = 55

        # 最多允许连续丢失 3 帧
        self.max_missing = 3

        self.last_candidate = None
        self.streak = 0
        self.missing = 0
        self.confirmed = False

    def reset_tracking(self):

        self.last_candidate = None
        self.streak = 0
        self.missing = 0
        self.confirmed = False

    def detect(self, frame):

        height, width = frame.shape[:2]
        image_area = width * height

        # ===== A. 颜色识别 =====

        hsv = cv2.cvtColor(
            frame, cv2.COLOR_BGR2HSV
        )

        mask1 = cv2.inRange(
            hsv,
            self.lower_red1,
            self.upper_red1
        )

        mask2 = cv2.inRange(
            hsv,
            self.lower_red2,
            self.upper_red2
        )

        mask = cv2.bitwise_or(mask1, mask2)

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            self.kernel
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            self.kernel
        )

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = []

        # ===== B. 面积与形状筛选 =====

        for contour in contours:

            area = cv2.contourArea(contour)

            x, y, w, h = cv2.boundingRect(
                contour
            )

            if not (
                self.min_area_ratio
                <= area / image_area
                <= self.max_area_ratio
            ):
                continue

            if w > width * self.max_width_ratio:
                continue

            if h > height * self.max_height_ratio:
                continue

            aspect = w / max(h, 1)

            if not (
                self.min_aspect_ratio
                <= aspect
                <= self.max_aspect_ratio
            ):
                continue

            fill = area / max(w * h, 1)

            if fill < self.min_fill_ratio:
                continue

            candidates.append({
                "x": x + w // 2,
                "y": y + h // 2,
                "width": w,
                "height": h,
                "area": area,
                "bbox": (x, y, w, h),
                "aspect_ratio": aspect,
                "fill_ratio": fill
            })

        candidates.sort(
            key=lambda b: b["area"],
            reverse=True
        )

        # ===== C. 寻找连续出现的目标 =====

        selected = None

        if self.last_candidate is not None:

            best_distance = float("inf")

            for candidate in candidates:

                distance = math.hypot(
                    candidate["x"]
                    - self.last_candidate["x"],

                    candidate["y"]
                    - self.last_candidate["y"]
                )

                if (
                    distance < self.max_movement
                    and distance < best_distance
                ):
                    best_distance = distance
                    selected = candidate

        # 没有正在跟踪的目标时，
        # 从面积最大的候选物开始
        if (
            selected is None
            and self.last_candidate is None
            and candidates
        ):
            selected = candidates[0]

        # ===== D. 更新连续识别计数 =====

        if selected is not None:

            self.last_candidate = selected
            self.missing = 0

            self.streak += 1

            if self.streak >= self.confirm_frames:
                self.confirmed = True

        else:

            self.missing += 1

            if self.missing > self.max_missing:
                self.reset_tracking()

        # ===== E. 仅返回当前帧已确认目标 =====

        blocks = []

        if self.confirmed and selected is not None:

            block = selected
            blocks.append(block)

            x, y, w, h = block["bbox"]

            cx = block["x"]
            cy = block["y"]

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                (cx, cy),
                4,
                (255, 255, 255),
                -1
            )

            cv2.putText(
                frame,
                f"BLOCK CONFIRMED ({cx},{cy})",
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        return frame, blocks, mask
def red_inside_circle_ratio(mask, zone, margin_px=5):
    """
    计算红色像素进入圆形目标区的比例。
    zone = (cx, cy, radius)
    margin_px = 圆形边界容差
    """
    import numpy as np

    cx, cy, radius = zone
    height, width = mask.shape[:2]

    ys, xs = np.ogrid[:height, :width]

    inside_circle = (
        (xs - cx) ** 2 + (ys - cy) ** 2
        <= (radius + margin_px) ** 2
    )

    red_pixels = mask > 0
    total_red = np.count_nonzero(red_pixels)

    if total_red == 0:
        return None

    inside_red = np.count_nonzero(
        red_pixels & inside_circle
    )

    return inside_red / total_red