
# control/robot_client.py

import time
import requests

# 修改为 Arduino 实际 IP
# ROBOT_IP = "172.20.10.3"
ROBOT_IP = "10.97.100.15"
# ROBOT_IP = "10.130.87.252"
BASE_URL = f"http://{ROBOT_IP}"

# (TCP connection timeout, HTTP response read timeout), in seconds.
# A failed command is NEVER retried automatically.
COMMAND_TIMEOUT = (0.8, 0.8)


def send_command(command):
    """发送旧版运动指令，兼容之前的导航程序。"""

    try:
        response = requests.get(
            f"{BASE_URL}/{command}",
            timeout=COMMAND_TIMEOUT,
            allow_redirects=False
        )
        response.raise_for_status()
        if response.status_code != 200 or response.text.strip() != "OK":
            print(f"A INVALID ACK [{command}]: {response.status_code}")
            return False
        return True

    except requests.exceptions.ConnectTimeout as error:
        print(f"A CONNECT TIMEOUT [{command}]: {error}")
        return False
    except requests.exceptions.ReadTimeout as error:
        # The command MAY already have executed. Do not retry motion blindly.
        print(f"A READ TIMEOUT [{command}] - command outcome unknown: {error}")
        return False
    except requests.exceptions.HTTPError as error:
        print(f"A HTTP ERROR [{command}]: {error}")
        return False
    except requests.RequestException as error:
        print(f"A COMMUNICATION ERROR [{command}]: {error}")
        return False


# Firmware V2: local pulse duration is limited to 20–150 ms.
MIN_PULSE_MS = 20
MAX_PULSE_MS = 150


def pulse(left, right, duration_ms):
    """Execute one locally timed pulse; OK means firmware has stopped.

    False means rejected or outcome unknown. Never retry a motion blindly.
    Caller must lock further motion and attempt stop on failure.
    """
    if any(type(v) is not int for v in (left, right, duration_ms)):
        print("A PULSE INVALID: integer PWM and duration required")
        return False
    if not (-255 <= left <= 255 and -255 <= right <= 255
            and MIN_PULSE_MS <= duration_ms <= MAX_PULSE_MS):
        print("A PULSE INVALID: PWM or duration out of range")
        return False
    return send_command(
        f"pulse?left={left}&right={right}&ms={duration_ms}"
    )


def set_wheel_speeds(left, right):
    """分别设置左轮与右轮 PWM，范围 -255~255。"""

    left = max(-255, min(255, int(left)))
    right = max(-255, min(255, int(right)))

    return send_command(
        f"drive?left={left}&right={right}"
    )


def stop():
    return set_wheel_speeds(0, 0)


def move_for(left, right, duration):
    """定时持续发送速度指令，结束后停止。"""

    start = time.monotonic()

    try:
        while time.monotonic() - start < duration:
            if not set_wheel_speeds(left, right):
                break

            time.sleep(0.1)

    finally:
        stop()


def main():

    print("Robot A - Differential Drive Test")
    print("1: Forward, equal PWM")
    print("2: Gentle left")
    print("3: Gentle right")
    print("4: Rotate left")
    print("5: Rotate right")
    print("0: Stop")
    print("Q: Quit")

    tests = {
        "1": (128, 120),
        "2": (100, 120),
        "3": (125, 100),
        "4": (-100, 100),
        "5": (100, -100)
    }

    while True:

        command = input("Select: ").strip().lower()

        if command == "q":
            stop()
            break

        if command == "0":
            stop()

        elif command in tests:
            left, right = tests[command]

            print(f"Left={left}, Right={right}")
            move_for(left, right, 0.5)

        else:
            print("Invalid command")


if __name__ == "__main__":
    main()
