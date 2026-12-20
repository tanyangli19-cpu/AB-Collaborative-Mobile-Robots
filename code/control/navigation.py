
# control/navigation.py
# Visual Differential Navigation V3

import math


class Navigator:

    def __init__(self):

        # 到达目标的像素距离
        self.distance_tolerance = 60

        # 首次对准角度
        self.align_tolerance = 12

        # 前进时超过此误差，重新对准
        self.realign_tolerance = 40

        # PWM 参数（后续需要实车校准）
        self.fast_speed = 150
        self.slow_speed = 110
        self.turn_speed = 110

        # 接近目标的减速距离（像素）
        self.slow_distance = 150

        # 差速比例系数
        self.steering_gain = 0.9

        # 最大左右轮差速修正量
        self.max_correction = 22

        self.mode = "ALIGN"

    def reset(self):
        self.mode = "ALIGN"

    def calculate(self, robot, target):

        x = robot["x"]
        y = robot["y"]
        heading = robot["angle"]

        tx, ty = target

        dx = tx - x
        dy = ty - y

        distance = math.hypot(dx, dy)

        target_angle = math.degrees(
            math.atan2(dy, dx)
        )

        error = (
            target_angle - heading + 180
        ) % 360 - 180

        # ===== 1. 终点判断 =====

        if distance <= self.distance_tolerance:
            self.mode = "DONE"

            return 0, 0, distance, error, "DONE"

        # ===== 2. 是否需要重新对准 =====

        if (
            self.mode == "DRIVE"
            and abs(error) > self.realign_tolerance
        ):
            self.mode = "ALIGN"

        # ===== 3. 原地对准 =====

        if self.mode == "ALIGN":

            if abs(error) <= self.align_tolerance:
                self.mode = "DRIVE"

            elif error > 0:
                return (
                    self.turn_speed,
                    -self.turn_speed,
                    distance,
                    error,
                    "ALIGN RIGHT"
                )

            else:
                return (
                    -self.turn_speed,
                    self.turn_speed,
                    distance,
                    error,
                    "ALIGN LEFT"
                )

        # ===== 4. 前进基础速度 =====

        if distance < self.slow_distance:
            base_speed = self.slow_speed
        else:
            base_speed = self.fast_speed

        # ===== 5. 比例差速修正 =====

        correction = self.steering_gain * error

        correction = max(
            -self.max_correction,
            min(self.max_correction, correction)
        )

        left_speed = int(base_speed + correction)
        right_speed = int(base_speed - correction)

        left_speed = max(0, min(255, left_speed))
        right_speed = max(0, min(255, right_speed))

        return (
            left_speed,
            right_speed,
            distance,
            error,
            "DRIVE"
        )
