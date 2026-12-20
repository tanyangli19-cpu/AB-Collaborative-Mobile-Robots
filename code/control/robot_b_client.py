"""Robot B HTTP client (UNO R4 WiFi, 180-degree lifting servo).

Compatible with the step-by-step alignment script: drive(), stop().
The Arduino accepts /lift?direction=up|down|home|stop and /lift?angle=...
"""
import requests

# ROBOT_IP = "172.20.10.5"  # Update if Arduino Serial Monitor reports another IP
# ROBOT_IP = "10.130.87.250"  # Update if Arduino Serial Monitor reports another IP
ROBOT_IP = "10.97.100.35"  # Update if Arduino Serial Monitor reports another IP
BASE_URL = f"http://{ROBOT_IP}"
COMMAND_TIMEOUT = (0.8, 1.5)
PULSE_TIMEOUT = (0.8, 1.5)
MIN_PULSE_MS = 20
MAX_PULSE_MS = 150
STATUS_TIMEOUT = (0.5, 1.5)


def send_command(command):
    """Return True on transport success; False on HTTP/connection failure."""
    try:
        response = requests.get(f"{BASE_URL}/{command}", timeout=COMMAND_TIMEOUT, allow_redirects=False)
        response.raise_for_status()
        # The firmware returns a plain-text error with HTTP 200 for invalid commands.
        if response.status_code != 200 or response.text.strip().startswith(("INVALID", "PULSE DENIED")):
            print("Robot B rejected command:", response.text.strip())
            return False
        return True
    except requests.RequestException as exc:
        print("Robot B communication error:", exc)
        return False


def pulse(left, right, duration_ms):
    """One local pulse. False means rejected or outcome unknown; never retry."""
    if any(type(v) is not int for v in (left, right, duration_ms)) or not (
        -255 <= left <= 255 and -255 <= right <= 255
        and MIN_PULSE_MS <= duration_ms <= MAX_PULSE_MS
    ):
        print("B PULSE INVALID: integer PWM -255..255, duration 20..150 ms")
        return False
    try:
        response = requests.get(
            f"{BASE_URL}/pulse?left={left}&right={right}&ms={duration_ms}",
            timeout=PULSE_TIMEOUT, allow_redirects=False)
        if response.status_code != 200 or response.text.strip() != "OK":
            print("B PULSE REJECTED / UNKNOWN ACK:", response.status_code, response.text.strip())
            return False
        return True
    except requests.RequestException as exc:
        print("B PULSE FAILED / OUTCOME UNKNOWN:", exc)
        return False


def drive(left, right):
    left = max(-255, min(255, int(left)))
    right = max(-255, min(255, int(right)))
    return send_command(f"drive?left={left}&right={right}")


def stop():
    return send_command("stop")


def lift_up(ms=None):
    """Slowly move toward 65 degrees. ms retained for old callers, ignored."""
    return send_command("lift?direction=up")


def lift_down(ms=None):
    """Slowly move toward 137 degrees. ms retained for old callers, ignored."""
    return send_command("lift?direction=down")


def lift_home():
    return send_command("lift?direction=home")


def lift_stop():
    """Freeze the target at the last commanded angle (servo holds position)."""
    return send_command("lift?direction=stop")


def lift_to_angle(angle):
    angle = int(angle)
    if not 65 <= angle <= 137:
        raise ValueError("Robot B lift angle must be 65..137")
    return send_command(f"lift?angle={angle}")


def magnet_on():
    return send_command("magnet?state=on")


def magnet_off():
    return send_command("magnet?state=off")


def all_stop():
    """Stop wheels and freeze lift; magnet intentionally remains unchanged."""
    return send_command("allstop")


def status():
    try:
        response = requests.get(f"{BASE_URL}/status", timeout=STATUS_TIMEOUT, allow_redirects=False)
        response.raise_for_status()
        return response.text.strip()
    except requests.RequestException as exc:
        print("Robot B status error:", exc)
        return None
