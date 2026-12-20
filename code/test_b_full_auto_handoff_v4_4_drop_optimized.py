"""Robot B V4.4: stable drop docking + original one-shot pickup and delivery.

G arms autonomous recognition of one stationary red block inside the handoff ROI.
Once armed, no left click, A key, or P key is needed. Right click saves drop D.
S stops/pauses; R resumes safe transport stages; manual controls remain.
Use the newly measured 134-degree pickup, 2-second magnet wait, dynamic turn toward D,
and 5px pickup / 15px box-drop image tolerance. Physical placement accuracy is not guaranteed.
Calibration JSON must describe the actual 134-degree pickup pose.
No obstacle avoidance, load sensor or guaranteed hand detection: clear the table.
"""
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from vision.camera import open_camera
from vision.aruco_detector import ArucoRobotDetector
from vision.block_detector import BlockDetector
from control import robot_b_client
from test_b_pickup_geometry import (
    detect_red_groups, draw_groups, draw_geometry, point_tuple, ROBOT_NAMES, ROBOT_B_ID,
)
from b_single_block_geometry import calculate_geometry
from b_shared_w import w_zone, draw_w, inside_w

ROOT = Path(__file__).resolve().parent
GEOMETRY_FILE = ROOT / 'data' / 'robot_b_geometry.json'
AUTO_CONFIG_FILE = ROOT / 'data' / 'robot_b_auto_v4_config.json'
CAMERA_ID, WIDTH, HEIGHT, FPS = 1, 1280, 720, 30

# The pulse values and lock strategy come from the user's working N-step script.
TURN_PWM = DRIVE_PWM = 110
TURN_PULSE, TURN_PULSE_FINE = 0.150, 0.070
DRIVE_PULSE, DRIVE_PULSE_FINE = 0.150, 0.070
MAX_HEADING_ERROR_DEG = 65.0
HEADING_TOLERANCE_DEG = 4.0
AUTO_FINE_HEADING_TOLERANCE_DEG = 2.0  # only auto, within 18 px
TOLERANCE_PX = 3.0
TRACK_RADIUS_PX = 45.0
STEP_COOLDOWN = 0.45
LOCK_DISTANCE_PX = 45.0
MAX_LOCKED_STEPS = 32
MAX_LOCKED_DISPLACEMENT_PX = 65.0

# V4.3: keep the established PWM/pulse limits; change only approach steering.
# The small forward arc is an experimental alternative to repeated in-place turns.
# Test it first on an empty, supervised table; motor response is hardware-dependent.
ARC_INNER_PWM = 80
ARC_PULSE = 0.040
NEAR_TURN_PULSE = 0.030
NEAR_FORWARD_PULSE = 0.030
NEAR_PROGRESS_EPS_PX = 0.8
NEAR_MAX_NO_PROGRESS_STEPS = 12
NEAR_MAX_TURN_REVERSALS = 3

# Precision pickup: bounded nominal/search tolerances and stable confirmation.
# This is IMAGE error, not physical millimetres; camera perspective can bias it.
AUTO_PICKUP_TOLERANCE_PX = 8.0
AUTO_CONFIRM_SEC = 0.25
AUTO_CONFIRM_MIN_SAMPLES = 3
AUTO_CONFIRM_SETTLE_SEC = 0.25
AUTO_CONFIRM_WINDOW = 5
AUTO_CONFIRM_EXIT_PX = 11.0
AUTO_CONFIRM_EXIT_COUNT = 3
AUTO_CONFIRM_TIMEOUT_SEC = 3.0
AUTO_CONFIRM_MAX_RETRIES_WITHOUT_MOVE = 3
# Separate pickup/drop stability thresholds for low-light testing.
AUTO_PICKUP_MAX_RANGE_PX = 4.0
AUTO_DROP_MAX_RANGE_PX = 8.0

# Box placement: 15px release limit; 20px drift threshold.
DROP_CONFIRM_SEC = 0.35
DROP_CONFIRM_SETTLE_SEC = 0.50
DROP_CONFIRM_TIMEOUT_SEC = 3.5
DROP_CONFIRM_EXIT_PX = 30.0
DROP_CONFIRM_MAX_STILL_RECHECKS = 2
DROP_FINE_START_PX = 45.0
DROP_NAV_WINDOW = 5
DROP_NAV_COOLDOWN_SEC = 0.60
DROP_FINE_TURN_PULSE = 0.030
DROP_FINE_DRIVE_PULSE = 0.030
DROP_FINE_ARC_PULSE = 0.040

# The current magnet calibration is most trustworthy near the camera centre.
# Check chassis ROTATION center horizontally at the moment of pickup.
# Change to False only if you have verified off-centre pickup geometry.
AUTO_REQUIRE_CENTER_ZONE = True
AUTO_CENTER_HALF_WIDTH_PX = 240.0
AUTO_MAX_STEPS = 55
AUTO_MAX_DURATION_SEC = 90.0
AUTO_LOST_TIMEOUT_SEC = 5.0
VISION_RECOVERY_FRAMES = 3
PICKUP_VERIFY_TIMEOUT_SEC = 5.0
PICKUP_VERIFY_SETTLE_SEC = 0.6
PICKUP_VERIFY_STABLE_SEC = 0.8
PICKUP_VERIFY_RADIUS_PX = 18.0
# Physical pickup bias, not a change to the measured 134-degree geometry.
# All five aims are forward of the red-block centre; no rearward search aim.
PICKUP_SEARCH_OFFSETS_MM = ((5., 0.), (7., 0.), (9., 0.), (7., 2.), (7., -2.)) # forward, left
PICKUP_MAX_RETRIES = len(PICKUP_SEARCH_OFFSETS_MM) - 1
SEARCH_TOLERANCE_PX = 6.0
VERIFY_BACK_TARGET_PX = 50.0
VERIFY_BACK_MIN_PX = 40.0
VERIFY_CLEAR_MIN_PX = 34.0
VERIFY_PRESENT_MIN_RED_FRACTION = 0.05
VERIFY_BACK_MAX_PX = 80.0
VERIFY_BACK_LEGACY_MAX_PX = 65.0
VERIFY_BACK_PULSE_RESERVE_PX = 12.0
VERIFY_BACK_MAX_PULSES = 12
VERIFY_CLEAR_MARGIN_PX = 4.0
VERIFY_EMPTY_MAX_RED_FRACTION = 0.01
VERIFY_BACK_TIMEOUT_SEC = 12.0
VERIFY_BACK_PULSE_SEC = 0.070
VERIFY_BACK_SETTLE_SEC = 0.50
VERIFY_STATIC_RADIUS_PX = 12.0
VERIFY_MOVED_RADIUS_PX = 16.0
VERIFY_LOCAL_RADIUS_PX = 95.0
RETRY_REACQUIRE_RADIUS_PX = 35.0  # bounded displacement from last failed pickup
RETRY_REACQUIRE_TIMEOUT_SEC = 12.0
RETRY_REACQUIRE_STABILITY_PX = 6.0
RETRY_RELEASE_CLEAR_PX = 24.0
PICKUP_CONTACT_TIMEOUT_SEC = 5.0
PICKUP_CONTACT_FRAMES = 5
PICKUP_CONTACT_MAX_RETRIES = 2
SERVO_TIMEOUT_SEC = 7.0
MAGNET_SETTLE_SEC = 2.0  # wait after magnet ON before raising
STATUS_INTERVAL_SEC = 0.25
# Delivery uses the calibrated 134-degree magnet contact point.
# No obstacle avoidance or load-detection sensor.
DELIVERY_TOLERANCE_PX = 18.0
PICKUP_FORWARD_LIMIT_PX = 4.0  # remaining error relative to the compensated aim, not the red centre
DROP_FORWARD_LIMIT_PX = 0.0
DROP_FORWARD_OVERSHOOT_PX = 10.0
DROP_LATERAL_LIMIT_PX = 15.0
DROP_RELEASE_FORWARD_LIMIT_PX = 2.0
TURN_90_TOLERANCE_DEG = 5.0
DROP_APPROACH_MARGIN_PX = 3.0
DROP_REALIGN_MAX = 2
TURN_90_CONFIRM_SEC = 0.55
TURN_90_COOLDOWN_SEC = 0.45
TURN_90_MAX_STEPS = 35
TRANSPORT_MAX_STEPS = 85
DELIVERY_TIMEOUT_SEC = 240.0  # includes bounded active verification and four search retries
DROP_SETTLE_SEC = 0.5
MAGNET_RELEASE_SETTLE_SEC = 0.7
# V4: automatic drop after stable visual alignment and state checks.
# For a supervised trial, change to True to require P at destination.
REQUIRE_DROP_CONFIRM_KEY = False
# Default configuration corresponds to the user's successful test frame.
# Coordinates are camera pixels, NOT millimetres; recalibrate if camera moves.
DEFAULT_AUTO_CONFIG = {
    'drop_point': [718, 228],
    'auto_arm_on_start': False,
    'candidate_stable_seconds': 2.0,
    'candidate_min_frames': 12,
    'candidate_max_spread_px': 8.0,
    'a_robot_clearance_px': 160.0,
}
AUTO_CONFIG = None
WINDOW = 'Robot B - PICKUP + TURN TO D + DELIVERY'

selected_anchor = None
current_groups = []
selection_revision = 0
drop_anchor = None
drop_revision = 0
mouse_locked = False


def mouse_callback(event, x, y, flags, userdata):
    global selected_anchor, selection_revision, drop_anchor, drop_revision
    if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
        return
    if mouse_locked:
        print('AUTO ACTIVE: PRESS S BEFORE CHANGING TARGETS')
        return
    if event == cv2.EVENT_RBUTTONDOWN:
        # One-time D configuration, persisted for the next run.
        if not (100 < x < WIDTH - 100 and 125 < y < HEIGHT - 90):
            print('DROP POINT TOO CLOSE TO IMAGE EDGE')
            return
        drop_anchor = np.array([x, y], dtype=float)
        drop_revision += 1
        AUTO_CONFIG['drop_point'] = [int(x), int(y)]
        save_auto_config(AUTO_CONFIG)
        print('DROP D SAVED:', point_tuple(drop_anchor))
        return
    if not current_groups:
        print('NO RED TARGET')
        return
    clicked = np.array([x, y], dtype=float)
    nearest = min(current_groups,
                  key=lambda g: np.linalg.norm(np.asarray(g['center']) - clicked))
    if np.linalg.norm(np.asarray(nearest['center']) - clicked) > 35:
        print('CLICK CLOSER TO A RED GROUP')
        return
    selected_anchor = np.asarray(nearest['center'], dtype=float)
    selection_revision += 1
    print('PICKUP TARGET SELECTED:', point_tuple(selected_anchor))


def find_selected_group(groups):
    if selected_anchor is None or not groups:
        return None
    nearest = min(groups,
                  key=lambda g: np.linalg.norm(np.asarray(g['center']) - selected_anchor))
    if np.linalg.norm(np.asarray(nearest['center']) - selected_anchor) > TRACK_RADIUS_PX:
        return None
    return nearest


def load_auto_config():
    AUTO_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    if AUTO_CONFIG_FILE.exists():
        raw = json.loads(AUTO_CONFIG_FILE.read_text(encoding='utf-8'))
        config = dict(DEFAULT_AUTO_CONFIG)
        config.update(raw)
    else:
        config = dict(DEFAULT_AUTO_CONFIG)
        save_auto_config(config)
    config.pop('handoff_rect', None)  # ignore legacy rectangular config
    dest = config['drop_point']
    if (len(dest) != 2 or not (100 < dest[0] < WIDTH - 100
            and 125 < dest[1] < HEIGHT - 90)):
        raise ValueError('Invalid drop_point; expected [x,y] inside image margins')
    return config


def save_auto_config(config):
    AUTO_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    AUTO_CONFIG_FILE.write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n',
                                encoding='utf-8')


def reset_auto_candidate(state):
    state['candidate_since'] = None
    state['candidate_samples'] = []


def candidate_in_handoff(groups, zone):
    choices = [np.asarray(g['center'], dtype=float) for g in groups if inside_w(g, zone)]
    return choices[0] if len(choices) == 1 else None


def a_near_handoff(a_center, block_point, zone, clearance):
    if a_center is None:
        return False  # B-only trial; remove A physically
    x, y, radius = zone
    inside_expanded = np.linalg.norm(np.asarray(a_center)-[x,y]) <= radius+35
    near_block = (block_point is not None and
                  np.linalg.norm(a_center - block_point) < clearance)
    return bool(inside_expanded or near_block)


def update_auto_candidate(state, groups, a_center, now, config, zone):
    point = candidate_in_handoff(groups, zone)
    if point is None or a_near_handoff(a_center, point,
                                      zone,
                                      config['a_robot_clearance_px']):
        reset_auto_candidate(state)
        return None
    samples = state['candidate_samples']
    if samples and np.linalg.norm(point - samples[0]) > 12.0:
        reset_auto_candidate(state)
        samples = state['candidate_samples']
    if state['candidate_since'] is None:
        state['candidate_since'] = now
    samples.append(point)
    if len(samples) > 100:
        del samples[:-100]
    if (now - state['candidate_since'] < config['candidate_stable_seconds']
            or len(samples) < config['candidate_min_frames']):
        return None
    spread = float(np.max(np.ptp(np.asarray(samples), axis=0)))
    if spread > config['candidate_max_spread_px']:
        reset_auto_candidate(state)
        return None
    return np.mean(np.asarray(samples), axis=0)


def original_target_matches(groups, origin, zone):
    return [np.asarray(g['center'], dtype=float) for g in groups
            if inside_w(g, zone) and np.linalg.norm(np.asarray(g['center'])-origin) <= PICKUP_VERIFY_RADIUS_PX]


def pickup_tolerance(state):
    return SEARCH_TOLERANCE_PX if state.get('pickup_retries', 0) else AUTO_PICKUP_TOLERANCE_PX


def search_offset_pixels(geometry, index):
    f, l = PICKUP_SEARCH_OFFSETS_MM[index]
    return (f * float(geometry['px_per_mm_forward']) * np.asarray(geometry['forward'], dtype=float)
            - l * float(geometry['px_per_mm_right']) * np.asarray(geometry['right'], dtype=float))


def compensated_pickup_target(origin, geometry, retry_index):
    if origin is None or geometry is None:
        return None
    return np.asarray(origin, dtype=float) + search_offset_pixels(geometry, retry_index)


def reverse_clearance(geometry, a_center, clearance):
    # Image margin and visible-A guard only. The operator must clear the physical
    # rear path and ensure the camera image margins correspond to tabletop space.
    f = np.asarray(geometry['forward'], dtype=float).copy()
    f /= max(float(np.linalg.norm(f)), 1e-9)
    for key, margin in (('rotation', 100.), ('marker', 65.), ('magnet', 90.)):
        p = np.asarray(geometry[key], dtype=float)
        for q in (p, p - 24.0*f):
            if not (margin < q[0] < WIDTH-margin and margin < q[1] < HEIGHT-margin):
                return False
    if a_center is not None:
        p = np.asarray(geometry['rotation'], dtype=float)
        a = np.asarray(a_center, dtype=float)
        if not np.isfinite(a).all():
            return False
        t = float(np.clip(np.dot(p-a, f), 0.0, 24.0))
        if np.linalg.norm(a-(p-t*f)) < clearance+60.0:
            return False
    return True


def verify_back_limit(delta, chassis_delta, pulses, a_center):
    a_visible = a_center is not None and np.isfinite(a_center).all()
    cap = VERIFY_BACK_MAX_PX if a_visible else VERIFY_BACK_LEGACY_MAX_PX
    return (pulses >= VERIFY_BACK_MAX_PULSES
            or max(np.linalg.norm(delta), np.linalg.norm(chassis_delta)) >= cap - VERIFY_BACK_PULSE_RESERVE_PX)


def verify_motion_observation(groups, origin, before_red, displacement):
    # Inspect all local contours, not only those contained in W: a lifted block
    # can move outside W. A red contour that moves with B is positive evidence.
    origin = np.asarray(origin, dtype=float)
    before = origin if before_red is None else np.asarray(before_red, dtype=float)
    displacement = np.asarray(displacement, dtype=float)
    if np.linalg.norm(displacement) < VERIFY_BACK_TARGET_PX:
        return 'AMBIGUOUS'
    expected = before + displacement
    local = [np.asarray(g['center'], dtype=float) for g in groups
             if min(np.linalg.norm(np.asarray(g['center'])-origin),
                    np.linalg.norm(np.asarray(g['center'])-expected)) <= VERIFY_LOCAL_RADIUS_PX]
    stationary = [p for p in local if np.linalg.norm(p-origin) <= VERIFY_STATIC_RADIUS_PX]
    moving = [p for p in local if np.linalg.norm(p-expected) <= VERIFY_MOVED_RADIUS_PX
              and np.linalg.norm(p-origin) > VERIFY_STATIC_RADIUS_PX]
    if len(local) == 1 and len(moving) == 1 and not stationary and before_red is not None:
        return 'MOVED_WITH_B'
    if len(local) == 1 and len(stationary) == 1 and not moving:
        return 'STILL_ON_TABLE'
    return 'AMBIGUOUS'


def original_roi_clearance(geometry, origin, start_forward):
    # Conservative image-space proxy only: the predicted 134-degree contact
    # point is NOT a measured silhouette of the lifted magnet/arm.
    origin = np.asarray(origin, dtype=float)
    f = np.asarray(geometry['forward'], dtype=float)
    f = f / max(float(np.linalg.norm(f)), 1e-9)
    initial_f = np.asarray(start_forward, dtype=float)
    initial_f = initial_f / max(float(np.linalg.norm(initial_f)), 1e-9)
    scale = max(float(geometry['px_per_mm_forward']), float(geometry['px_per_mm_right']))
    radius = max(12.0, 12.5 * scale + 3.0)
    gap = min(float(np.dot(origin - np.asarray(geometry['magnet']), f)),
              float(np.dot(origin - np.asarray(geometry['magnet']), initial_f)))
    required = max(VERIFY_CLEAR_MIN_PX, 2.0 * radius + VERIFY_CLEAR_MARGIN_PX)
    in_frame = (radius < origin[0] < WIDTH-radius and radius < origin[1] < HEIGHT-radius)
    return bool(in_frame and gap >= required), gap, required, radius


def verify_original_empty(mask, groups, origin, radius):
    # Inspect mask pixels as well as filtered contours; small red remnants
    # are not positive evidence of an empty tabletop.
    x, y = np.asarray(origin, dtype=float)
    if mask is None or mask.shape[:2] != (HEIGHT, WIDTH):
        return False, 1.0
    x0, x1 = int(np.floor(x-radius)), int(np.ceil(x+radius))+1
    y0, y1 = int(np.floor(y-radius)), int(np.ceil(y+radius))+1
    if x0 < 0 or y0 < 0 or x1 > WIDTH or y1 > HEIGHT:
        return False, 1.0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = (xx-x)**2 + (yy-y)**2 <= radius**2
    fraction = float(np.count_nonzero(mask[y0:y1, x0:x1][disk])) / max(1, int(disk.sum()))
    local_red = any(np.linalg.norm(np.asarray(g['center']) - [x,y]) <= radius + 4.0 for g in groups)
    return bool(not local_red and fraction <= VERIFY_EMPTY_MAX_RED_FRACTION), fraction


def classify_original_roi(mask, groups, origin, radius):
    # Clearance is checked once before observation. Inspect only the fixed ROI.
    if mask is None or mask.shape[:2] != (HEIGHT, WIDTH):
        return 'AMBIGUOUS', None
    x, y = np.asarray(origin, dtype=float)
    if not (radius < x < WIDTH-radius-1 and radius < y < HEIGHT-radius-1):
        return 'AMBIGUOUS', None
    empty, fraction = verify_original_empty(mask, groups, origin, radius)
    if empty:
        return 'ORIGIN_CLEAR_EMPTY', fraction
    if fraction >= VERIFY_PRESENT_MIN_RED_FRACTION:
        return 'STILL_ON_TABLE', fraction
    return 'AMBIGUOUS', fraction


def classify_limited_backtrack(mask, groups, origin, radius, displacement, gap):
    """At a bounded stop, require positive contour evidence, not disappearance.

    The 134-degree projected magnet is not the actual lifted silhouette.
    A stationary contour near the original block can authorize a safe retry;
    an empty ROI alone cannot authorize transport when full clearance failed.
    """
    kind, fraction = classify_original_roi(mask, groups, origin, radius)
    origin = np.asarray(origin, dtype=float)
    displacement = np.asarray(displacement, dtype=float)
    if (not np.isfinite(displacement).all() or not np.isfinite(gap)
            or np.linalg.norm(displacement) < VERIFY_BACK_MIN_PX
            or gap < VERIFY_CLEAR_MIN_PX):
        return 'AMBIGUOUS', fraction
    expected = origin + displacement
    local = [np.asarray(g['center'], dtype=float) for g in groups
             if min(np.linalg.norm(np.asarray(g['center']) - origin),
                    np.linalg.norm(np.asarray(g['center']) - expected)) <= VERIFY_LOCAL_RADIUS_PX]
    if len(local) != 1:
        return 'AMBIGUOUS', fraction
    p = local[0]
    static = np.linalg.norm(p-origin) <= VERIFY_STATIC_RADIUS_PX
    moved = np.linalg.norm(p-expected) <= VERIFY_MOVED_RADIUS_PX
    if kind == 'STILL_ON_TABLE' and static and not moved:
        return 'STILL_ON_TABLE', fraction
    if kind == 'ORIGIN_CLEAR_EMPTY' and moved and not static:
        return 'MOVED_WITH_B', fraction
    return 'AMBIGUOUS', fraction


def retry_release_clear(geometry, groups, anchor=None):
    if geometry is None:
        return False
    p = np.asarray(geometry['magnet'], dtype=float)
    if not (100 < p[0] < WIDTH-100 and 90 < p[1] < HEIGHT-90):
        return False
    if anchor is not None and np.linalg.norm(p-anchor) > 5.0:
        return False
    return all(np.linalg.norm(p-np.asarray(g['center'], dtype=float)) > RETRY_RELEASE_CLEAR_PX for g in groups)


def observe_pickup_roi(state, geometry, mask, groups):
    full_clear, gap, required, radius = original_roi_clearance(geometry, state['pickup_origin'], state['verify_forward'])
    displacement = np.asarray(geometry['rotation']) - state['verify_start_rotation']
    backward = -float(np.dot(displacement, state['verify_forward']))
    if full_clear and backward >= VERIFY_BACK_MIN_PX:
        state['verify_full_clear'] = True
        kind, fraction = classify_original_roi(mask, groups, state['pickup_origin'], state['verify_roi_radius'])
        return kind, fraction, full_clear, gap, required
    # Hysteresis only maintains a previously strictly confirmed empty ROI.
    # Vision recovery / phase changes reset verify_kind, so cannot seed it.
    x, y = state['pickup_origin']
    if (state.get('verify_full_clear') and state.get('verify_kind') == 'ORIGIN_CLEAR_EMPTY'
            and np.isfinite([gap, required, radius]).all()
            and radius < x < WIDTH-radius and radius < y < HEIGHT-radius
            and backward >= VERIFY_BACK_MIN_PX
            and gap >= max(VERIFY_CLEAR_MIN_PX, required - 2.0)):
        kind, fraction = classify_original_roi(mask, groups, state['pickup_origin'], state['verify_roi_radius'])
        if kind == 'ORIGIN_CLEAR_EMPTY':
            return kind, fraction, full_clear, gap, required
    if backward < VERIFY_BACK_MIN_PX:
        kind, fraction = 'AMBIGUOUS', None
    else:
        kind, fraction = classify_limited_backtrack(mask, groups, state['pickup_origin'], state['verify_roi_radius'], displacement, gap)
    return kind, fraction, full_clear, gap, required


def stable_pickup_observation(state, kind, now):
    if state.get('verify_kind') != kind:
        state['verify_kind'] = kind
        state['verify_since'] = now
        state['verify_frames'] = 1
        print('PICKUP VISION:', kind)
        return False
    state['verify_frames'] += 1
    return state['verify_frames'] >= 5 and now-state['verify_since'] >= PICKUP_VERIFY_STABLE_SEC


def parse_status():
    raw = robot_b_client.status()
    if not raw or not isinstance(raw, str):
        return None
    fields = {}
    for line in raw.splitlines():
        if '=' in line:
            k, v = line.split('=', 1)
            fields[k.strip()] = v.strip()
    return fields


class AutoStatusUnavailable(RuntimeError):
    pass


def auto_status():
    status = parse_status()
    if not status or not all(k in status for k in ('LIFT_ANGLE', 'LIFT_TARGET', 'LIFT', 'MAGNET')):
        raise AutoStatusUnavailable('B /status unavailable or incomplete')
    return status


def recover_auto_status():
    # Stop is idempotent; never replay a movement or actuator command.
    if not checked_command('STATUS LOST WHEEL STOP', robot_b_client.stop):
        return False
    for attempt in range(1, 3):
        time.sleep(0.3)
        try:
            auto_status()
        except AutoStatusUnavailable:
            print(f'B STATUS RETRY {attempt}/2 FAILED', flush=True)
        else:
            print(f'B STATUS RETRY {attempt}/2 RECOVERED | DISCARD OLD FRAME', flush=True)
            return True
    return False


def servo_at(status, angle):
    return bool(status and status.get('LIFT_ANGLE') == str(angle)
                and status.get('LIFT_TARGET') == str(angle)
                and status.get('LIFT') == 'STOP')


def checked_command(name, fn):
    try:
        if fn() is not True:
            raise RuntimeError(name + ' returned False')
        print(name)
        return True
    except Exception as exc:
        print(name, 'FAILED:', exc)
        return False


def send_pulse(left, right, duration):
    """Arduino owns timing; never retry an ambiguous movement."""
    ms = int(round(duration * 1000))
    if not 20 <= ms <= 150:
        raise ValueError(f'Invalid local pulse {ms}ms')
    try:
        if robot_b_client.pulse(left, right, ms) is not True:
            raise RuntimeError('LOCAL PULSE FAILED / OUTCOME UNKNOWN')
    except Exception:
        try:
            if robot_b_client.stop() is not True:
                print('STOP FAILED - CUT MOTOR POWER')
        except Exception:
            print('STOP FAILED - CUT MOTOR POWER')
        raise
    print(f'LOCAL PULSE | L={left} R={right} ms={ms}')


def calculate_error(geometry, target):
    difference = np.asarray(target) - np.asarray(geometry['magnet'])
    forward_error = float(np.dot(difference, geometry['forward']))
    right_error = float(np.dot(difference, geometry['right']))
    return forward_error, right_error, float(np.linalg.norm(difference))


def calculate_navigation_error(geometry, target):
    center = np.asarray(geometry['rotation'], dtype=float)
    magnet = np.asarray(geometry['magnet'], dtype=float)
    forward = np.asarray(geometry['forward'], dtype=float)
    right = np.asarray(geometry['right'], dtype=float)
    to_target = np.asarray(target, dtype=float) - center
    to_magnet = magnet - center
    target_f = float(np.dot(to_target, forward))
    target_r = float(np.dot(to_target, right))
    magnet_f = float(np.dot(to_magnet, forward))
    magnet_r = float(np.dot(to_magnet, right))
    radius = float(np.hypot(target_f, target_r))
    if radius < abs(magnet_r) + 2.0:
        return None
    heading = (np.arctan2(target_r, target_f)
               - np.arcsin(np.clip(magnet_r / radius, -1.0, 1.0)))
    heading = (heading + np.pi) % (2 * np.pi) - np.pi
    travel = np.sqrt(max(0.0, radius**2 - magnet_r**2)) - magnet_f
    return float(np.degrees(heading)), float(travel)


def precision_command(heading, travel, ef, er, distance, tolerance):
    """Bounded local correction, with smaller pulses for the final 15px.
    Heading and travel are the offset-magnet inverse geometry solution.
    Pulse calibration is empirical; verify on the real chassis.
    """
    if distance <= tolerance:
        return None
    if abs(heading) > 2.0 or (abs(er) > 3.0 and abs(er) >= abs(ef)):
        direction = 1 if heading > 0 else -1 if heading < 0 else (1 if er > 0 else -1)
        duration = 0.070 if abs(heading) > 8.0 else 0.030 if abs(heading) > 3.5 else 0.020
        return direction * TURN_PWM, -direction * TURN_PWM, duration, 'PRECISION TURN', direction
    if abs(travel) > 2.0 or abs(ef) > 2.0:
        direction = 1 if (travel if abs(travel) > 2.0 else ef) > 0 else -1
        duration = 0.070 if abs(travel) > 15.0 else 0.030 if abs(travel) > 8.0 else 0.020
        trim = int(round(np.clip(1.8 * heading, -8, 8))) if direction > 0 else 0
        return direction * DRIVE_PWM + trim, direction * DRIVE_PWM - trim, duration, 'PRECISION DRIVE', 0
    direction = 1 if er > 0 else -1
    return direction * TURN_PWM, -direction * TURN_PWM, 0.020, 'PRECISION LATERAL', direction


def choose_navigation_command(heading, travel, ef, er, distance, auto):
    """Return (left_pwm, right_pwm, seconds, label, turn_sign).

    Pure decision logic: never sends a command. A short forward arc is preferred
    when the target is close, ahead, and a small lateral correction is needed.
    It avoids the original left/right spin oscillation at ~20-30 image pixels.
    """
    if auto:
        # Heading is the chassis heading needed for the offset magnet, not
        # the bearing from the magnet alone. Never blindly drive on large lateral error.
        if distance <= AUTO_PICKUP_TOLERANCE_PX:
            return None
        if distance <= 30.0:
            return precision_command(heading, travel, ef, er, distance, AUTO_PICKUP_TOLERANCE_PX)
        lateral_priority = distance <= 45.0 and abs(er) > 8.0 and (abs(ef) <= 12.0 or abs(er) >= abs(ef))
        tolerance = 8.0 if distance > 100.0 else 5.0 if distance > 45.0 else 3.0
        if lateral_priority or abs(heading) > tolerance:
            sign = (1 if er > 0 else -1) if lateral_priority else (1 if heading > 0 else -1)
            left, right = (TURN_PWM, -TURN_PWM) if sign > 0 else (-TURN_PWM, TURN_PWM)
            if distance <= 45.0:
                duration = 0.070 if abs(er) > 20.0 and abs(heading) > 6.0 else 0.030
            else:
                duration = 0.150 if abs(heading) > 22.0 else 0.070 if abs(heading) > 7.0 else 0.030
            return left, right, duration, 'LATERAL TURN' if lateral_priority else ('TURN RIGHT' if sign > 0 else 'TURN LEFT'), sign
        if abs(travel) > TOLERANCE_PX:
            sign = 1 if travel > 0 else -1
            # Negative heading calls for slower left wheel, positive for slower right.
            # Reverse uses symmetric PWM; reassess heading after each bounded pulse.
            trim = int(round(max(-18.0, min(18.0, 1.8 * heading)))) if sign > 0 else 0
            left, right = sign * DRIVE_PWM + trim, sign * DRIVE_PWM - trim
            duration = 0.150 if abs(travel) > 45.0 and distance > 65.0 else 0.070 if abs(travel) > 15.0 and distance > 25.0 else 0.030
            return left, right, duration, 'GUIDED FORWARD' if sign > 0 else 'REVERSE', 0
        if abs(er) > 3.0:
            sign = 1 if er > 0 else -1
            left, right = (TURN_PWM, -TURN_PWM) if sign > 0 else (-TURN_PWM, TURN_PWM)
            return left, right, 0.030, 'MICRO TURN', sign
        if abs(ef) > 2.0:
            pwm = DRIVE_PWM if ef > 0 else -DRIVE_PWM
            return pwm, pwm, 0.030, 'MICRO DRIVE', 0
        return None
    if abs(heading) > HEADING_TOLERANCE_DEG:
        sign = 1 if heading > 0 else -1
        left, right = (TURN_PWM, -TURN_PWM) if sign > 0 else (-TURN_PWM, TURN_PWM)
        return left, right, TURN_PULSE if abs(heading) > 20.0 else TURN_PULSE_FINE, 'MANUAL TURN', sign
    if abs(travel) > TOLERANCE_PX:
        pwm = DRIVE_PWM if travel > 0 else -DRIVE_PWM
        return pwm, pwm, DRIVE_PULSE if abs(travel) > 35.0 else DRIVE_PULSE_FINE, 'MANUAL DRIVE', 0
    return None


def choose_pickup_navigation_command(heading, travel, ef, er, distance, tolerance):
    """Pickup-only staged approach; preserve offset-magnet geometry and safety gates."""
    if distance <= tolerance:
        return None
    # Forward arcs only when the target is ahead and longitudinal error dominates.
    # Cap pulse by both remaining chassis travel and magnet forward error.
    if (distance > 15.0 and ef > 8.0 and travel > 8.0
            and abs(er) < ef and abs(heading) <= (8.0 if distance > 100.0 else 5.0)):
        remaining = min(ef, travel)
        duration = (0.150 if distance > 60.0 and remaining > 45.0
                    else 0.100 if distance > 30.0 and remaining > 25.0
                    else 0.070 if remaining > 15.0 else 0.030)
        trim = int(round(np.clip(1.8 * heading, -18, 18)))
        return DRIVE_PWM + trim, DRIVE_PWM - trim, duration, 'PICKUP GUIDED FORWARD', 0
    if distance <= 15.0:
        command = precision_command(heading, travel, ef, er, distance, tolerance)
        if command is None:
            return None
        left, right, duration, label, sign = command
        return left, right, max(0.030, duration), label, sign
    # Keep conservative original turns/reverse when the forward arc is unsafe.
    return choose_navigation_command(heading, travel, ef, er, distance, True)


def arrival_ready(errors, tolerance, forward_limit):
    ef, er, distance = errors
    return distance <= tolerance and ef <= forward_limit


def pickup_ready(errors, tolerance):
    return arrival_ready(errors, tolerance, min(tolerance, PICKUP_FORWARD_LIMIT_PX))


def drop_ready(errors):
    ef, er, distance = errors
    return (-DROP_FORWARD_OVERSHOOT_PX + DROP_APPROACH_MARGIN_PX <= ef <= DROP_FORWARD_LIMIT_PX
            and abs(er) <= DROP_LATERAL_LIMIT_PX - DROP_APPROACH_MARGIN_PX
            and distance <= DELIVERY_TOLERANCE_PX - DROP_APPROACH_MARGIN_PX)


def drop_release_ready(errors):
    ef, er, distance = errors
    return (-DROP_FORWARD_OVERSHOOT_PX <= ef <= DROP_RELEASE_FORWARD_LIMIT_PX
            and abs(er) <= DROP_LATERAL_LIMIT_PX and distance <= DELIVERY_TOLERANCE_PX)


def final_forward_command(heading, ef, er, distance, tolerance, forward_limit):
    # A single measured correction, not a blind extra travel after alignment.
    if distance <= tolerance and ef > forward_limit and abs(er) <= tolerance and abs(heading) <= 4.0:
        trim = int(round(np.clip(1.8 * heading, -8, 8)))
        return DRIVE_PWM + trim, DRIVE_PWM - trim, 0.020, 'FINAL FORWARD', 0
    return None


def choose_drop_navigation_command(heading, travel, ef, er, distance):
    """Fast approach, then measured short pulses near the box."""
    if drop_ready((ef, er, distance)):
        return None
    if distance <= 30.0 and abs(er) <= DROP_LATERAL_LIMIT_PX - DROP_APPROACH_MARGIN_PX and abs(heading) <= 8.0:
        if ef > DROP_FORWARD_LIMIT_PX:
            duration = 0.070 if ef > 20.0 else 0.050 if ef > 10.0 else 0.030 if ef > 4.0 else 0.020
            return DRIVE_PWM, DRIVE_PWM, duration, 'BOX FINAL FORWARD', 0
        if ef < -DROP_FORWARD_OVERSHOOT_PX + DROP_APPROACH_MARGIN_PX:
            return -DRIVE_PWM, -DRIVE_PWM, 0.020, 'BOX FINAL REVERSE', 0
    if abs(heading) > (12.0 if distance > 80.0 else 8.0 if distance > 45.0 else 4.0):
        sign = 1 if heading > 0 else -1
        duration = 0.150 if abs(heading) > 22 else 0.070 if abs(heading) > 8 else 0.030
        return sign*TURN_PWM, -sign*TURN_PWM, duration, 'BOX TURN', sign
    if abs(travel) > 3.0:
        sign = 1 if travel > 0 else -1
        trim = int(round(np.clip(1.8*heading, -18, 18))) if sign > 0 else 0
        if sign > 0:
            duration = 0.150 if distance > 45.0 and travel > 35.0 else 0.100 if distance > 30.0 and travel > 25.0 else 0.070 if travel > 20.0 else 0.050 if travel > 10.0 else 0.030 if travel > 4.0 else 0.020
        else:
            duration = 0.070 if abs(travel) > 20.0 else 0.030
        return sign*DRIVE_PWM+trim, sign*DRIVE_PWM-trim, duration, 'BOX DRIVE', 0
    return precision_command(heading, travel, ef, er, distance, 3.0)


def navigation_step(geometry, target, errors, state, auto=False, required_servo=90,
                    max_heading_deg=MAX_HEADING_ERROR_DEG, purpose="pickup"):
    """Execute one bounded turn, straight drive, or near-target forward arc.

    Returns 'moved', 'aligned', 'near', 'waiting', or 'blocked'.
    Never moves without a current ArUco pose, a target, and a valid lift status.
    """
    if geometry is None or target is None or errors is None:
        print('NO VALID B POSE OR TARGET')
        return 'blocked'
    if time.monotonic() - state['last_step'] < STEP_COOLDOWN:
        return 'waiting'
    status = auto_status() if auto else parse_status()
    if not servo_at(status, required_servo):
        print(f'NAVIGATION BLOCKED: SERVO NOT AT {required_servo}/STOP')
        return 'blocked'

    ef, er, distance = errors
    if (drop_ready(errors) if auto and purpose == 'drop' else pickup_ready(errors, pickup_tolerance(state)) if auto and purpose == 'pickup' else distance <= TOLERANCE_PX):
        checked_command('FINAL PICKUP ZONE - STOP', robot_b_client.stop)
        return 'aligned'
    if state['locked_target'] is not None:
        if state['locked_steps'] >= MAX_LOCKED_STEPS:
            print('LOCKED STEP LIMIT - STOP')
            return 'blocked'
        moved = float(np.linalg.norm(
            np.asarray(geometry['magnet']) - state['lock_start_magnet']))
        if moved >= MAX_LOCKED_DISPLACEMENT_PX:
            print('LOCKED MOVEMENT LIMIT - STOP')
            return 'blocked'
    mx, my = geometry['magnet']
    tx, ty = target
    if not (100 < mx < WIDTH - 100 and 90 < my < HEIGHT - 90
            and 100 < tx < WIDTH - 100 and 90 < ty < HEIGHT - 90):
        print('TOO CLOSE TO IMAGE EDGE')
        return 'blocked'
    navigation = calculate_navigation_error(geometry, target)
    if navigation is None:
        print('TARGET TOO CLOSE TO ROTATION CENTER')
        return 'blocked'
    heading, travel = navigation
    if abs(heading) > max_heading_deg:
        print(f'HEADING {heading:+.1f} TOO LARGE - REPOSITION MANUALLY')
        return 'blocked'

    # A finite no-progress budget protects against endless tiny motor pulses.
    # It is reset after a measurable improvement or on a new navigation stage.
    if auto and distance <= 45.0 and purpose == 'pickup':
        best = state.get('near_best_error')
        if best is None or distance < best - NEAR_PROGRESS_EPS_PX:
            state['near_best_error'] = distance
            state['near_no_progress'] = 0
            state['near_turn_reversals'] = 0
        elif state.get('near_last_observation_step') != state.get('auto_steps'):
            state['near_no_progress'] = state.get('near_no_progress', 0) + 1
        state['near_last_observation_step'] = state.get('auto_steps')
        if state.get('near_no_progress', 0) >= NEAR_MAX_NO_PROGRESS_STEPS:
            print('NEAR NAVIGATION NO PROGRESS - STOP; MANUAL REPOSITION MAY BE NEEDED')
            return 'blocked'
    elif auto:
        state['near_best_error'] = None
        state['near_no_progress'] = 0
        state['near_last_turn_sign'] = 0
        state['near_turn_reversals'] = 0

    command = (choose_drop_navigation_command(heading, travel, ef, er, distance)
               if auto and purpose == 'drop'
               else choose_pickup_navigation_command(heading, travel, ef, er, distance, pickup_tolerance(state))
               if auto and purpose == 'pickup'
               else choose_navigation_command(heading, travel, ef, er, distance, auto))
    if auto and purpose == 'pickup' and not pickup_ready(errors, pickup_tolerance(state)) and distance <= pickup_tolerance(state):
        command = final_forward_command(heading, ef, er, distance, pickup_tolerance(state), min(pickup_tolerance(state), PICKUP_FORWARD_LIMIT_PX))
        if command is None:
            command = precision_command(heading, travel, ef, er, distance, min(pickup_tolerance(state), PICKUP_FORWARD_LIMIT_PX))
    if command is None:
        print(f'NEAR TARGET | heading={heading:+.1f}deg '
              f'travel={travel:+.1f}px error={distance:.1f}px')
        return 'near'
    left, right, duration, action, turn_sign = command

    # Count reversals of in-place turns, but do not treat gentle arcs as spins.
    if auto and distance <= 45.0 and purpose == 'pickup':
        last_sign = state.get('near_last_turn_sign', 0)
        if turn_sign and last_sign and turn_sign != last_sign:
            state['near_turn_reversals'] = state.get('near_turn_reversals', 0) + 1
        if turn_sign:
            state['near_last_turn_sign'] = turn_sign
        else:
            state['near_last_turn_sign'] = 0
        if state.get('near_turn_reversals', 0) >= NEAR_MAX_TURN_REVERSALS:
            print('NEAR TURN OSCILLATION LIMIT - STOP; CHECK GEOMETRY AND WHEEL RESPONSE')
            return 'blocked'

    print(f'{"AUTO " if auto else ""}{action} | forward={ef:+.1f}px '
          f'right={er:+.1f}px distance={distance:.1f}px '
          f'heading={heading:+.1f}deg travel={travel:+.1f}px '
          f'pwm=({left},{right}) pulse={duration*1000:.0f}ms')
    send_pulse(left, right, duration)
    state['last_step'] = time.monotonic()
    state['confirm_retries'] = 0
    if purpose == 'drop':
        state['drop_still_rechecks'] = 0
    if state['locked_target'] is not None:
        state['locked_steps'] += 1
    if auto:
        state['auto_steps'] += 1
    return 'moved'


AUTO_PHASES = (
    'HOMING', 'APPROACH', 'CONFIRM', 'LOWERING', 'PICKUP_CONTACT', 'MAGNETIZING', 'RAISING', 'VERIFY_PICKUP', 'VERIFY_BACK', 'VERIFY_OBSERVE',
    'RETRY_LOWER', 'RETRY_RELEASE', 'RETRY_HOME', 'RETRY_REACQUIRE',
    'TURN_TO_D', 'TRANSPORT', 'DROP_CONFIRM', 'WAIT_DROP_CONFIRM',
    'DROP_LOWER', 'DROP_SETTLE', 'DROP_REALIGN_RAISE', 'DROP_RELEASE', 'DROP_HOME',
)
TRANSPORT_PHASES = ('TURN_TO_D', 'TRANSPORT', 'DROP_CONFIRM', 'WAIT_DROP_CONFIRM')


def is_auto_active(state):
    return state['phase'] in AUTO_PHASES


def abort_auto(state, reason, hard_fault=False):
    print('AUTO STOP / MANUAL TAKEOVER:', reason)
    wheels_ok = checked_command('WHEELS STOP', robot_b_client.stop)
    lift_ok = checked_command('LIFT STOP (HOLD)', robot_b_client.lift_stop)
    if not (wheels_ok and lift_ok):
        hard_fault = True
        print('B STOP UNCONFIRMED - CUT MOTOR POWER; INSPECT HARDWARE', flush=True)
    state['paused_from'] = state['phase']
    state['phase'] = 'PAUSED'
    state['fault'] = state['fault'] or hard_fault
    print('MAGNET UNCHANGED. MANUAL: U/D/H/X/M/O, W/Z/J/L. '
          'R MAY RESUME TRANSPORT IF SAFE.')


def set_phase(state, phase):
    state['phase'] = phase
    state['phase_since'] = time.monotonic()
    state['status_checked'] = 0.0
    reset_confirmation_samples(state)
    if phase in ('TRANSPORT', 'DROP_CONFIRM'):
        state['drop_nav_samples'] = []
    if phase in ('VERIFY_PICKUP', 'VERIFY_BACK', 'VERIFY_OBSERVE', 'RETRY_REACQUIRE'):
        state['verify_kind'] = None
        state['verify_since'] = None
        state['verify_frames'] = 0
    if phase == 'RETRY_REACQUIRE':
        state['retry_candidate_anchor'] = None
        state['retry_last_log'] = 0.0
    print('AUTO PHASE:', phase)


def reset_confirmation_samples(state):
    state['confirm_samples'] = []
    state['confirm_over_count'] = 0
    state['confirm_last_log'] = 0.0


def confirm_alignment(state, now, errors, tolerance, max_range, label):
    """Stationary, multi-frame confirmation; different DROP and PICKUP limits."""
    if label == 'PICKUP':
        elapsed = now - state['phase_since']
        if elapsed >= AUTO_CONFIRM_TIMEOUT_SEC:
            print('PICKUP CONFIRM TIMEOUT; RESUMING ALIGNMENT')
            return 'retry'
        if elapsed < AUTO_CONFIRM_SETTLE_SEC:
            return 'wait'
        samples = state['confirm_samples']
        samples.append((now, float(errors[0]), float(errors[1]), float(errors[2])))
        while len(samples) > AUTO_CONFIRM_MIN_SAMPLES and samples[1][0] <= now - AUTO_CONFIRM_SEC:
            samples.pop(0)
        recent = np.asarray(samples, dtype=float)
        if len(recent) < AUTO_CONFIRM_MIN_SAMPLES:
            return 'wait'
        median = float(np.median(recent[-3:, 3]))
        forward_median = float(np.median(recent[-3:, 1]))
        forward_limit = min(tolerance, PICKUP_FORWARD_LIMIT_PX)
        peak = float(np.max(recent[:, 3]))
        spread = float(np.max(np.ptp(recent[:, 1:], axis=0)))
        # Keep the exit threshold relative to the active pickup tolerance.
        exit_px = min(AUTO_CONFIRM_EXIT_PX, tolerance + 3.0)
        state['confirm_over_count'] = state['confirm_over_count'] + 1 if (median > exit_px or forward_median > forward_limit + 1.5) else 0
        if now - state['confirm_last_log'] >= 0.35:
            print(f'PICKUP SIMPLE CONFIRM | raw={errors[2]:.2f}px median3={median:.2f}px forward_median={forward_median:+.2f}px max={peak:.2f}px range={spread:.2f}px')
            state['confirm_last_log'] = now
        if state['confirm_over_count'] >= AUTO_CONFIRM_EXIT_COUNT:
            return 'retry'
        if (now-samples[0][0] >= AUTO_CONFIRM_SEC and median <= tolerance
                and peak <= tolerance+2.0 and spread <= max_range
                and forward_median <= forward_limit + 0.5 and errors[0] <= forward_limit + 2.0):
            print(f'PICKUP FINAL ALIGNMENT | median3={median:.2f}px | max={peak:.2f}px')
            return 'ready'
        return 'wait'
    is_drop = label == 'DROP'
    settle_sec = DROP_CONFIRM_SETTLE_SEC if is_drop else AUTO_CONFIRM_SETTLE_SEC
    confirm_sec = DROP_CONFIRM_SEC if is_drop else AUTO_CONFIRM_SEC
    timeout_sec = DROP_CONFIRM_TIMEOUT_SEC if is_drop else AUTO_CONFIRM_TIMEOUT_SEC
    exit_px = DROP_CONFIRM_EXIT_PX if is_drop else min(AUTO_CONFIRM_EXIT_PX, tolerance + 0.3)
    elapsed = now - state['phase_since']
    samples = state['confirm_samples']

    if elapsed >= timeout_sec:
        # If the magnet is within release tolerance but vision is noisy,
        # retry confirmation WHILE STOPPED, not another motor correction.
        if is_drop and samples and errors[2] <= tolerance:
            tail = np.asarray(samples[-AUTO_CONFIRM_WINDOW:], dtype=float)
            if float(np.median(tail[:, 3])) <= tolerance:
                print('DROP NOISY BUT WITHIN TOLERANCE; RECHECK WHILE STOPPED')
                return 'still_recheck'
        print(f'{label} CONFIRM TIMEOUT; RESUMING ALIGNMENT')
        return 'retry'
    if elapsed < settle_sec:
        return 'wait'

    samples.append((now, float(errors[0]), float(errors[1]), float(errors[2])))
    while len(samples) > AUTO_CONFIRM_WINDOW and samples[1][0] <= now - confirm_sec:
        samples.pop(0)
    if len(samples) < AUTO_CONFIRM_WINDOW:
        return 'wait'
    recent = np.asarray(samples[-AUTO_CONFIRM_WINDOW:], dtype=float)
    filtered_error = float(np.median(recent[:, 3]))
    if filtered_error > exit_px:
        state['confirm_over_count'] += 1
    else:
        state['confirm_over_count'] = 0
    window = np.asarray(samples, dtype=float)
    spread = float(np.max(np.ptp(window[:, 1:], axis=0)))
    if now - state['confirm_last_log'] >= 0.35:
        print(f'{label} CONFIRM | raw={errors[2]:.2f}px '
              f'| median5={filtered_error:.2f}px | range={spread:.2f}px '
              f'| frames={len(samples)} | over_limit={state["confirm_over_count"]} '
              f'| span={now-samples[0][0]:.2f}s | max5={float(np.max(recent[:,3])):.2f}px')
        state['confirm_last_log'] = now
    if state['confirm_over_count'] >= AUTO_CONFIRM_EXIT_COUNT:
        print(f'{label} SUSTAINED DRIFT; RESUMING ALIGNMENT')
        return 'retry'
    if (len(samples) >= AUTO_CONFIRM_MIN_SAMPLES
            and now - samples[0][0] >= confirm_sec
            and float(np.median(window[:, 3])) <= tolerance
            and filtered_error <= tolerance
            and errors[2] <= tolerance
            and float(np.max(recent[:, 3])) <= tolerance
            and spread <= max_range):
        print(f'{label} FINAL ALIGNMENT | raw={errors[2]:.2f}px '
              f'| median5={filtered_error:.2f}px | range={spread:.2f}px '
              f'| frames={len(samples)}')
        return 'ready'
    return 'wait'


def retry_confirmation(state, next_phase):
    # A failed confirmation is not a wheel pulse. Preserve all motion limits.
    # Also bound repeated confirmation attempts if no correction occurs.
    state['confirm_retries'] = state.get('confirm_retries', 0) + 1
    if state['confirm_retries'] >= AUTO_CONFIRM_MAX_RETRIES_WITHOUT_MOVE:
        abort_auto(state, 'REPEATED CONFIRMATION FAILURE WITHOUT MOVEMENT')
    else:
        set_phase(state, next_phase)


def in_center_zone(geometry):
    if geometry is None:
        return False
    chassis_x = float(geometry['rotation'][0])
    return abs(chassis_x - WIDTH / 2.0) <= AUTO_CENTER_HALF_WIDTH_PX


def turn_error_right_deg(geometry, desired_forward):
    """Positive = turn right; camera image coordinate system is handled
    through the measured robot-forward and robot-right axes, not screen angles.
    """
    forward = np.asarray(geometry['forward'], dtype=float)
    right = np.asarray(geometry['right'], dtype=float)
    goal = np.asarray(desired_forward, dtype=float)
    return float(np.degrees(np.arctan2(np.dot(goal, right),
                                      np.dot(goal, forward))))


def manual_jog(key):
    """A single bounded wheel pulse; no continuously-running manual command."""
    status = parse_status()
    if not (servo_at(status, 65) or servo_at(status, 90)):
        print('MANUAL JOG BLOCKED: LIFT MUST BE AT 65 OR 90 / STOP')
        return
    pulses = {
        ord('w'): (110, 110, 0.070, 'JOG FORWARD'),
        ord('z'): (-110, -110, 0.070, 'JOG REVERSE'),
        ord('j'): (-110, 110, 0.070, 'JOG LEFT'),
        ord('l'): (110, -110, 0.070, 'JOG RIGHT'),
    }
    left, right, duration, name = pulses[key]
    print(name, f'{duration * 1000:.0f}ms')
    send_pulse(left, right, duration)


def begin_drop(state, geometry, errors, recover_status=False):
    """Only lower when camera sees a stable, aligned, center-zone drop."""
    if geometry is None or errors is None:
        print('DROP BLOCKED: ARUCO NOT VISIBLE')
        return
    if not drop_ready(errors):
        print(f'DROP BLOCKED: ERROR {errors[2]:.2f}px | FORWARD {errors[0]:+.2f}px | LIMIT '
              f'{DELIVERY_TOLERANCE_PX:.1f}px')
        return
    if AUTO_REQUIRE_CENTER_ZONE and not in_center_zone(geometry):
        print('DROP BLOCKED: CHASSIS OUTSIDE CAMERA CENTER ZONE')
        return
    status = auto_status() if recover_status else parse_status()
    if not servo_at(status, 65) or status.get('MAGNET') != 'ON':
        print('DROP BLOCKED: NEED LIFT 65/STOP AND MAGNET ON')
        return
    if checked_command('AUTO DROP LOWER 134', lambda: robot_b_client.lift_to_angle(134)):
        set_phase(state, 'DROP_LOWER')
    else:
        abort_auto(state, 'DROP LOWER COMMAND FAILED', True)


def detect_shared_markers(raw, detector):
    """One detection on the unmodified frame; display and control share corners.
    Use the project's tuned ArucoRobotDetector backend, not the default helper.
    A missing/duplicate/nonfinite marker never supplies a cached control pose.
    """
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detector.detectMarkers(gray)
    frame = raw.copy()
    marker_map = {}
    if ids is None:
        return frame, marker_map
    duplicates = set()
    for c, marker_id in zip(corners, ids.flatten()):
        marker_id = int(marker_id)
        points = np.asarray(c, dtype=float).reshape(4, 2)
        if marker_id in marker_map:
            duplicates.add(marker_id)
        if not np.isfinite(points).all():
            duplicates.add(marker_id)
            continue
        marker_map[marker_id] = points
    for marker_id in duplicates:
        marker_map.pop(marker_id, None)
    if marker_map:
        valid_ids = np.array(list(marker_map), dtype=np.int32).reshape(-1, 1)
        valid_corners = [v.astype(np.float32).reshape(1, 4, 2)
                         for v in marker_map.values()]
        cv2.aruco.drawDetectedMarkers(frame, valid_corners, valid_ids)
    return frame, marker_map


def b_vision_diagnostic(camera, raw, markers, label):
    try:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
        print(f'B VISION {label} | IDs={sorted(markers)} | focus={camera.get(cv2.CAP_PROP_FOCUS)} | autofocus={camera.get(cv2.CAP_PROP_AUTOFOCUS)} | frame_sharpness={sharp:.1f}', flush=True)
        folder = ROOT / 'data' / 'b_vision_debug'
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / (str(time.time_ns()) + '_' + label + '.png')), raw)
    except Exception as exc:
        print('B VISION DIAGNOSTIC FAILED:', exc, flush=True)


def main():
    global selected_anchor, current_groups, selection_revision
    global drop_anchor, drop_revision, mouse_locked, AUTO_CONFIG
    AUTO_CONFIG = load_auto_config()
    zone = w_zone(WIDTH, HEIGHT)
    drop_anchor = np.asarray(AUTO_CONFIG['drop_point'], dtype=float)
    drop_revision = 0
    calibration = json.loads(GEOMETRY_FILE.read_text(encoding='utf-8'))
    if calibration.get('aruco_id') != ROBOT_B_ID:
        raise ValueError('Wrong calibration: expected Robot B ArUco ID 2')
    if calibration.get('magnet_reference_servo_deg') != 134 or not all(
        k in calibration for k in ('magnet_forward_mm', 'magnet_left_mm')
    ):
        raise ValueError('134-degree magnet calibration missing; calibrate first')

    camera = open_camera(CAMERA_ID, WIDTH, HEIGHT, FPS)
    detector = ArucoRobotDetector(ROBOT_NAMES)
    if not callable(getattr(getattr(detector, 'detector', None), 'detectMarkers', None)):
        camera.release()
        raise RuntimeError('Expected tuned vision.aruco_detector backend; no motion permitted')
    block_detector = BlockDetector()
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, mouse_callback)
    state = {
        'phase': 'IDLE', 'phase_since': time.monotonic(),
        'auto_started': 0.0, 'auto_steps': 0, 'status_checked': 0.0,
        'last_step': 0.0, 'locked_target': None, 'locked_steps': 0,
        'lock_start_magnet': None, 'active_revision': selection_revision,
        'pickup_retries': 0, 'pickup_origin': None, 'retry_first_origin': None, 'pickup_offset': np.zeros(2),
        'pickup_contact_target': None, 'pickup_contact_retries': 0,
        'verify_start_magnet': None, 'verify_start_rotation': None, 'verify_forward': None,
        'verify_before_red': None, 'verify_back_steps': 0, 'verify_last_step': 0.0,
        'retry_release_anchor': None,
        'fault': False, 'missing_since': None, 'recovery_frames': 0,
        'confirm_retries': 0,
        'near_best_error': None, 'near_no_progress': 0,
        'near_last_observation_step': None, 'near_last_turn_sign': 0,
        'near_turn_reversals': 0,
        'drop_nav_samples': [], 'drop_still_rechecks': 0,
        'paused_from': None, 'turn_target_forward': None,
        'turn_steps': 0, 'turn_last_step': 0.0,
        'transport_steps': 0, 'turn_stable_since': None, 'drop_realign_attempts': 0,
        'drop_snapshot': None, 'active_drop_revision': drop_revision,
        'auto_armed': bool(AUTO_CONFIG['auto_arm_on_start']),
        'candidate_since': None, 'candidate_samples': [],
    }
    print('=' * 55)
    print('ROBOT B FORWARD BIASED PICK V3 | PICK +5mm | DROP F=-10..0px | LATERAL<=15px')
    print('B FINAL | PICKUP 8/6px FORWARD 4px | VERIFY BACK 80px MAX WITH A VISIBLE | 2px HYSTERESIS')
    print('ROBOT B V4.4 SHARED ARUCO / ONE BLOCK / FORWARD PICK SEARCH / BOX DROP 18PX')
    print('PHYSICAL MOTOR CUTOFF REQUIRED; S works between HTTP calls')
    print('GEOMETRY: use actual 134-degree magnet calibration')
    print('SHARED W:', zone, '| FIXED DROP D:', AUTO_CONFIG['drop_point'])
    print('G = ARM / DISARM AUTO DETECTION; RIGHT CLICK = SAVE NEW DROP D')
    print('AUTO PICKUP: FORWARD AIMS 5/7/9/7/7mm; NO REARWARD SEARCH AIM; POST-LIFT BACKTRACK VERIFY RETAINED')
    print('S = STOP/PAUSE; R = RESUME SAFE TRANSPORT; K = SAFE RESET/RETRY')
    print('I = ROBOT STATUS; A = MANUAL START (optional fallback)')
    print('MANUAL: W FORWARD / Z BACK / J LEFT / L RIGHT (SHORT PULSES)')
    print('MANUAL: U UP 65 / D DOWN 134 / H HOME 90 / X HOLD')
    print('MANUAL: M MAGNET ON / O MAGNET OFF; C CLEAR PICKUP; Q QUIT')
    print(f'PICKUP: nominal <= {AUTO_PICKUP_TOLERANCE_PX:.0f}px; search aim <= {SEARCH_TOLERANCE_PX:.0f}px; MAGNET ON WAIT 2.0s; TURN TO D')
    print(f'DROP: <= {DELIVERY_TOLERANCE_PX:.0f}px, {DROP_CONFIRM_SEC:.2f}s STABLE; AUTOMATIC RELEASE')
    print('AUTO START: ONE STABLE RED BLOCK IN W, VISIBLE A MARKER ID 0 CLEAR')
    print('INITIAL AUTO ARMED:', state['auto_armed'], '| PRESS G TO ARM IF FALSE')
    print('FIRST TRIAL: CLEAR TABLE, SUPERVISE NEAR-TARGET ARCS; S TO STOP')
    if AUTO_REQUIRE_CENTER_ZONE:
        print(f'PICKUP CENTRE ZONE: chassis X within '
              f'{AUTO_CENTER_HALF_WIDTH_PX:.0f}px of camera centre')
    print('=' * 55)
    try:
        if not checked_command('INITIAL WHEELS STOP', robot_b_client.stop):
            state['fault'] = True
            return
        print('B VISION HOME-SHARED | RAW 1280x720 | DRIVER FOCUS UNCHANGED | NO CACHED POSE', flush=True)
        last_visibility = None
        while True:
            now = time.monotonic()
            ok, raw = camera.read()
            if not ok or raw is None:
                abort_auto(state, 'CAMERA FAILED', True)
                break
            if raw.shape[:2] != (HEIGHT, WIDTH):
                abort_auto(state, "CAMERA RESOLUTION CHANGED", True)
                break
            frame, marker_map = detect_shared_markers(raw, detector)
            _, _, mask = block_detector.detect(raw.copy())
            current_groups = detect_red_groups(mask)
            draw_groups(frame, current_groups)
            corners = marker_map.get(ROBOT_B_ID)
            geometry = calculate_geometry(corners, calibration) if corners is not None else None
            a_corners = marker_map.get(0)  # Robot A = permanent ArUco ID 0
            a_center = (np.mean(np.asarray(a_corners).reshape(-1, 2), axis=0)
                        if a_corners is not None else None)

            visibility = (0 in marker_map, ROBOT_B_ID in marker_map)
            if visibility != last_visibility:
                if not all(visibility) and last_visibility is not None:
                    if not checked_command('B VISION DIAGNOSTIC WHEEL STOP', robot_b_client.stop):
                        abort_auto(state, 'VISION STOP FAILED', True)
                        break
                label = ('MISSING' if not all(visibility) else
                         'VISIBLE' if last_visibility is None else 'RESTORED')
                b_vision_diagnostic(camera, raw, marker_map, label)
                last_visibility = visibility

            # Do not change pickup/drop target mid-cycle; mouse is locked while
            # automatic. Keep the original red-group lock strategy for pickup.
            if state['active_revision'] != selection_revision or selected_anchor is None:
                if is_auto_active(state):
                    abort_auto(state, 'PICKUP TARGET CHANGED / CLEARED')
                state['locked_target'] = None
                state['locked_steps'] = 0
                state['lock_start_magnet'] = None
                state['active_revision'] = selection_revision
            if state['active_drop_revision'] != drop_revision:
                if is_auto_active(state):
                    abort_auto(state, 'DROP TARGET CHANGED')
                elif (state['phase'] == 'PAUSED' and
                      state.get('paused_from') in TRANSPORT_PHASES and
                      drop_anchor is not None):
                    state['drop_snapshot'] = drop_anchor.copy()
                    print('PAUSED DELIVERY POINT UPDATED:', point_tuple(drop_anchor))
                state['active_drop_revision'] = drop_revision
            mouse_locked = is_auto_active(state)

            # Pause if A is visibly too close to moving B. This is a limited
            # marker-based guard, NOT full obstacle/people detection.
            if (a_center is not None and geometry is not None
                    and state['phase'] in ('APPROACH', 'CONFIRM', 'VERIFY_BACK', 'VERIFY_OBSERVE', 'TURN_TO_D', 'TRANSPORT', 'DROP_CONFIRM', 'DROP_LOWER', 'DROP_SETTLE', 'DROP_REALIGN_RAISE')
                    and np.linalg.norm(a_center - np.asarray(geometry['rotation']))
                    < AUTO_CONFIG['a_robot_clearance_px']):
                abort_auto(state, 'ROBOT A TOO CLOSE TO MOVING B')
                state['auto_armed'] = False

            # Auto-select exactly one stationary red block in shared W.
            # No auto retry after DONE or PAUSED; user must reset/re-arm.
            auto_ready = False
            if state['phase'] == 'IDLE' and state['auto_armed'] and not state['fault']:
                candidate = update_auto_candidate(state, current_groups, a_center,
                                                  now, AUTO_CONFIG, zone)
                if candidate is not None and geometry is not None and drop_anchor is not None:
                    selected_anchor = candidate.copy()
                    selection_revision += 1
                    state['active_revision'] = selection_revision
                    state['locked_target'] = None
                    state['locked_steps'] = 0
                    state['lock_start_magnet'] = None
                    auto_ready = True
                    state['auto_armed'] = False  # one-shot, no unexpected repeats
                    print('AUTO HANDOFF READY | stable block=', point_tuple(candidate))
            else:
                reset_auto_candidate(state)

            delivery_mode = state['phase'] in (
                'TURN_TO_D', 'TRANSPORT', 'DROP_CONFIRM', 'WAIT_DROP_CONFIRM',
                'DROP_LOWER', 'DROP_SETTLE', 'DROP_REALIGN_RAISE', 'DROP_RELEASE', 'DROP_HOME', 'DONE',
            ) or (state['phase'] == 'PAUSED' and
                  state.get('paused_from') in TRANSPORT_PHASES)
            group = None if state['locked_target'] is not None else find_selected_group(current_groups)
            visible_target = np.asarray(group['center'], dtype=float) if group else None
            if (not delivery_mode and state['phase'] not in ('HOMING', 'LOWERING', 'PICKUP_CONTACT', 'MAGNETIZING', 'RAISING', 'VERIFY_PICKUP', 'VERIFY_BACK', 'VERIFY_OBSERVE', 'RETRY_LOWER', 'RETRY_RELEASE', 'RETRY_HOME', 'RETRY_REACQUIRE') and state['locked_target'] is None
                    and geometry is not None and visible_target is not None):
                _, _, dist = calculate_error(geometry, compensated_pickup_target(visible_target, geometry, state['pickup_retries']))
                if dist <= LOCK_DISTANCE_PX:
                    state['locked_target'] = visible_target.copy()
                    state['lock_start_magnet'] = np.asarray(geometry['magnet']).copy()
                    state['locked_steps'] = 0
                    print('TARGET LOCKED | position=', point_tuple(state['locked_target']),
                          '| distance=', round(dist, 1))
            pickup_target = (state['locked_target'].copy()
                             if state['locked_target'] is not None else visible_target)
            target = (np.asarray(state['drop_snapshot'], dtype=float)
                      if delivery_mode and state['drop_snapshot'] is not None
                      else compensated_pickup_target(pickup_target, geometry, state['pickup_retries']))
            errors = calculate_error(geometry, target) if geometry is not None and target is not None else None

            if geometry is not None:
                draw_geometry(frame, geometry)
            if geometry is not None and target is not None:
                cv2.circle(frame, point_tuple(target), 12, (255, 0, 255), 2)
                cv2.line(frame, point_tuple(geometry['magnet']),
                         point_tuple(target), (255, 0, 255), 2)
            if state['locked_target'] is not None and not delivery_mode:
                cv2.circle(frame, point_tuple(state['locked_target']), 19,
                           (0, 165, 255), 2)
            draw_w(frame, zone)
            if a_center is not None:
                cv2.drawMarker(frame, point_tuple(a_center), (0, 200, 255),
                               cv2.MARKER_TILTED_CROSS, 24, 2)
            if drop_anchor is not None:
                dp = point_tuple(drop_anchor)
                cv2.drawMarker(frame, dp, (255, 255, 0), cv2.MARKER_CROSS, 28, 2)
                cv2.putText(frame, 'DROP', (dp[0] + 12, dp[1] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

            # Existing centre-zone indicator: a warning, not a perspective correction.
            zone_left = int(WIDTH / 2 - AUTO_CENTER_HALF_WIDTH_PX)
            zone_right = int(WIDTH / 2 + AUTO_CENTER_HALF_WIDTH_PX)
            cv2.line(frame, (zone_left, 122), (zone_left, HEIGHT - 1),
                     (160, 160, 160), 1)
            cv2.line(frame, (zone_right, 122), (zone_right, HEIGHT - 1),
                     (160, 160, 160), 1)
            if geometry is not None and not in_center_zone(geometry):
                cv2.putText(frame, 'CHASSIS OUTSIDE CENTRAL CALIBRATION ZONE',
                            (15, 146), cv2.FONT_HERSHEY_SIMPLEX,
                            0.56, (0, 165, 255), 2)

            # Process keys BEFORE the state machine; S can interrupt between pulses.
            cv2.rectangle(frame, (0, 0), (1200, 120), (30, 30, 30), -1)
            cv2.putText(frame, f"B | {state['phase']} | pick {state['auto_steps']} | move {state['transport_steps']}",
                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            error_label = ('NO VALID TARGET / ARUCO' if errors is None else
                           f'FORWARD {errors[0]:+.1f}px RIGHT {errors[1]:+.1f}px DIST {errors[2]:.1f}px')
            cv2.putText(frame, error_label, (15, 65), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 2)
            cv2.putText(frame, f"G=ARM AUTO [{('ON' if state['auto_armed'] else 'OFF')}] "
                        'RIGHT=SAVE D S=STOP AUTO VERIFY R=RESUME K=RESET',
                        (15, 100), cv2.FONT_HERSHEY_SIMPLEX,
                        0.57, (255, 255, 255), 2)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('g'), ord('G')):
                if state['phase'] != 'IDLE' or state['fault']:
                    print('AUTO ARM REFUSED: NEED IDLE AND NO FAULT')
                else:
                    state['auto_armed'] = not state['auto_armed']
                    reset_auto_candidate(state)
                    print('AUTO ARMED:', state['auto_armed'])
                continue
            if key in (ord('k'), ord('K')):
                # Allow a supervised retry after a non-fault pickup pause.
                # Never reset an interrupted transport or a magnet-held load.
                safe_pickup_pause = (state['phase'] == 'PAUSED'
                                     and state['paused_from'] in
                                     ('HOMING', 'APPROACH', 'CONFIRM'))
                if state['phase'] != 'DONE' and not safe_pickup_pause:
                    print('RESET BLOCKED: K ALLOWED AFTER DONE OR SAFE PICKUP PAUSE')
                elif state['fault']:
                    print('RESET BLOCKED: HARD FAULT - INSPECT AND RESTART')
                else:
                    status = parse_status()
                    if not servo_at(status, 90) or status.get('MAGNET') != 'OFF':
                        print('RESET BLOCKED: NEED LIFT 90/STOP AND MAGNET OFF')
                    elif not checked_command('RESET WHEELS STOP', robot_b_client.stop):
                        state['fault'] = True
                    else:
                        selected_anchor = None
                        selection_revision += 1
                        state['active_revision'] = selection_revision
                        state['locked_target'] = None
                        state['locked_steps'] = 0
                        state['lock_start_magnet'] = None
                        state['drop_snapshot'] = None
                        state['pickup_offset'] = np.zeros(2)
                        state['pickup_retries'] = 0
                        state['auto_armed'] = False
                        state['auto_steps'] = 0
                        state['near_best_error'] = None
                        state['near_no_progress'] = 0
                        state['near_last_observation_step'] = None
                        state['near_last_turn_sign'] = 0
                        state['near_turn_reversals'] = 0
                        state['drop_nav_samples'] = []
                        state['drop_still_rechecks'] = 0
                        state['missing_since'] = None
                        state['paused_from'] = None
                        reset_auto_candidate(state)
                        set_phase(state, 'IDLE')
                        print('SAFE RESET COMPLETE: PRESS G TO RE-ARM')
                continue
            if auto_ready and key == 255:
                key = ord('a')  # reuse the proven V3 start checks and state machine
            if key in (ord('q'), ord('Q'), 27):
                if is_auto_active(state):
                    abort_auto(state, 'QUIT')
                break
            if key in (ord('s'), ord('S')):
                state['auto_armed'] = False
                reset_auto_candidate(state)
                if is_auto_active(state):
                    abort_auto(state, 'USER PRESSED S')
                else:
                    if not checked_command('MANUAL WHEELS STOP', robot_b_client.stop):
                        state['fault'] = True
                continue
            if key in (ord('i'), ord('I')):
                print('ROBOT B STATUS:', robot_b_client.status())
                continue
            if key in (ord('p'), ord('P')) and state['phase'] == 'WAIT_DROP_CONFIRM':
                begin_drop(state, geometry, errors)
                continue
            if is_auto_active(state):
                if key not in (255,):
                    print('AUTO RUNNING: S/Q/I; PICKUP VERIFICATION AUTOMATIC')
            else:
                if key in (ord('c'), ord('C')):
                    selected_anchor = None
                    selection_revision += 1
                    state['locked_target'] = None
                    state['locked_steps'] = 0
                    state['lock_start_magnet'] = None
                    state['drop_snapshot'] = None
                    print('PICKUP TARGET CLEARED; SAVED DROP D UNCHANGED')
                elif key in (ord('h'), ord('H')):
                    checked_command('LIFT HOME 90', robot_b_client.lift_home)
                elif key in (ord('d'), ord('D')):
                    checked_command('LIFT DOWN 134', lambda: robot_b_client.lift_to_angle(134))
                elif key in (ord('u'), ord('U')):
                    checked_command('LIFT UP 65', robot_b_client.lift_up)
                elif key in (ord('x'), ord('X')):
                    checked_command('LIFT STOP', robot_b_client.lift_stop)
                elif key in (ord('m'), ord('M')):
                    checked_command('MAGNET ON', robot_b_client.magnet_on)
                elif key in (ord('o'), ord('O')):
                    checked_command('MAGNET OFF - WARNING: LOAD MAY FALL', robot_b_client.magnet_off)
                elif key in (ord('w'), ord('W'), ord('z'), ord('Z'),
                             ord('j'), ord('J'), ord('l'), ord('L')):
                    if state['fault']:
                        print('FAULT - INSPECT AND RESTART')
                        continue
                    try:
                        manual_jog(ord(chr(key).lower()))
                    except Exception as exc:
                        state['fault'] = True
                        print('MANUAL JOG ERROR:', exc, 'CUT MOTOR POWER IF NECESSARY')
                elif key in (ord('n'), ord('N')):
                    if state['fault']:
                        print('FAULT - RESTART PROGRAM')
                    else:
                        try:
                            navigation_step(geometry, pickup_target,
                                            calculate_error(geometry, pickup_target)
                                            if geometry is not None and pickup_target is not None
                                            else None, state)
                        except Exception as exc:
                            state['fault'] = True
                            print('MOTOR ERROR:', exc, 'CUT MOTOR POWER IF STILL MOVING')
                elif key in (ord('r'), ord('R')):
                    if state['phase'] != 'PAUSED' or state['paused_from'] not in TRANSPORT_PHASES:
                        print('RESUME BLOCKED: ONLY INTERRUPTED TURN / TRANSPORT CAN RESUME')
                    elif state['fault'] or geometry is None or state['drop_snapshot'] is None:
                        print('RESUME BLOCKED: FAULT / MISSING ARUCO / DROP POINT')
                    else:
                        s = parse_status()
                        if not servo_at(s, 65) or s.get('MAGNET') != 'ON':
                            print('RESUME BLOCKED: NEED SERVO 65/STOP AND MAGNET ON')
                        elif not checked_command('RESUME WHEEL STOP', robot_b_client.stop):
                            state['fault'] = True
                        else:
                            phase_to_resume = ('TURN_TO_D' if state['paused_from'] == 'TURN_TO_D'
                                               else 'TRANSPORT')
                            state['missing_since'] = None
                            state['last_step'] = 0.0
                            state['transport_steps'] = 0
                            state['near_best_error'] = None
                            state['near_no_progress'] = 0
                            state['near_last_observation_step'] = None
                            state['near_last_turn_sign'] = 0
                            state['near_turn_reversals'] = 0
                            state['drop_nav_samples'] = []
                            state['drop_still_rechecks'] = 0
                            state['confirm_retries'] = 0
                            state['turn_last_step'] = 0.0
                            state['turn_stable_since'] = None
                            state['auto_started'] = time.monotonic()
                            set_phase(state, phase_to_resume)
                elif key in (ord('p'), ord('P')):
                    print('V4 AUTO DROP: P IS NOT REQUIRED')
                elif key in (ord('a'), ord('A')):
                    if state['fault']:
                        print('FAULT - RESTART PROGRAM')
                    elif (geometry is None or pickup_target is None or drop_anchor is None
                          or not any(inside_w(g, zone) and np.linalg.norm(np.asarray(g['center'])-pickup_target) <= 12 for g in current_groups)):
                        print('START NEEDS ARUCO ID 2, RED BLOCK IN W, SAVED DROP D')
                    else:
                        try:
                            s = parse_status()
                            if not s or s.get('MAGNET') != 'OFF':
                                print('AUTO REFUSED: MAGNET MUST BE OFF; CHECK I STATUS')
                            elif not checked_command('AUTO INITIAL STOP', robot_b_client.stop):
                                state['fault'] = True
                            else:
                                state['drop_snapshot'] = drop_anchor.copy()
                                state['pickup_retries'] = 0
                                state['pickup_origin'] = None
                                state['pickup_offset'] = np.zeros(2)
                                state['active_drop_revision'] = drop_revision
                                state['auto_steps'] = 0
                                state['confirm_retries'] = 0
                                state['transport_steps'] = 0
                                state['turn_steps'] = 0
                                state['turn_target_forward'] = None
                                state['auto_started'] = time.monotonic()
                                state['missing_since'] = None
                                state['last_step'] = 0.0
                                state['near_best_error'] = None
                                state['near_no_progress'] = 0
                                state['near_last_observation_step'] = None
                                state['near_last_turn_sign'] = 0
                                state['near_turn_reversals'] = 0
                                state['drop_nav_samples'] = []
                                state['drop_still_rechecks'] = 0
                                state['paused_from'] = None
                                if not servo_at(s, 90):
                                    if checked_command('AUTO HOME TO 90', robot_b_client.lift_home):
                                        set_phase(state, 'HOMING')
                                    else:
                                        abort_auto(state, 'HOME COMMAND FAILED', True)
                                else:
                                    set_phase(state, 'APPROACH')
                        except Exception as exc:
                            abort_auto(state, f'START ERROR: {exc}', True)

            # One cycle only. Never automatically restart after DONE/PAUSED.
            phase = state['phase']
            if not is_auto_active(state):
                continue
            now = time.monotonic()
            if now - state['auto_started'] > DELIVERY_TIMEOUT_SEC:
                abort_auto(state, 'OVERALL DELIVERY TIMEOUT')
                continue
            if phase in ('APPROACH', 'CONFIRM', 'TURN_TO_D', 'TRANSPORT',
                         'DROP_CONFIRM', 'WAIT_DROP_CONFIRM', 'VERIFY_PICKUP', 'VERIFY_BACK', 'VERIFY_OBSERVE'):
                if geometry is None or (target is None and phase not in ('TURN_TO_D', 'VERIFY_PICKUP', 'VERIFY_BACK', 'VERIFY_OBSERVE')):
                    if phase in ('CONFIRM', 'DROP_CONFIRM'):
                        reset_confirmation_samples(state)
                    state['recovery_frames'] = 0
                    if phase in ('VERIFY_PICKUP', 'VERIFY_BACK', 'VERIFY_OBSERVE'):
                        state['verify_kind'] = None
                        state['verify_since'] = None
                        state['verify_frames'] = 0
                    state['turn_stable_since'] = None
                    state['drop_nav_samples'] = []
                    if state['missing_since'] is None:
                        if not checked_command('VISION LOST WHEEL STOP', robot_b_client.stop):
                            abort_auto(state, 'VISION STOP FAILED', True)
                            continue
                        state['missing_since'] = now

                        print("========== VISION LOST ==========")
                        print("PHASE:", phase)
                        print("B ARUCO:", "LOST" if geometry is None else "OK")
                        print("RED TARGET:", "LOST" if visible_target is None else "OK")
                        print("LOCKED TARGET:", state['locked_target'] is not None)
                        print("NAVIGATION TARGET:", "LOST" if target is None else "OK")
                        print("=================================")
                    elif now - state['missing_since'] > AUTO_LOST_TIMEOUT_SEC:
                        abort_auto(state, ('B ARUCO LOST' if geometry is None else 'NAVIGATION TARGET LOST'))
                    continue
                if state['missing_since'] is not None:
                    state['recovery_frames'] += 1
                    if now - state['missing_since'] > AUTO_LOST_TIMEOUT_SEC:
                        abort_auto(state, 'VISION RECOVERY TIMEOUT')
                        continue
                    if state['recovery_frames'] < VISION_RECOVERY_FRAMES:
                        continue
                    print('VISION RECOVERED | 3 consecutive frames | RECOMPUTE FROM LIVE POSE')
                    state['last_step'] = now
                    state['turn_last_step'] = now
                    if phase == 'VERIFY_BACK':
                        state['verify_last_step'] = now
                    if phase == 'VERIFY_OBSERVE':
                        state['verify_kind'] = None
                        state['verify_since'] = None
                        state['verify_frames'] = 0
                    state['near_best_error'] = None
                    state['near_no_progress'] = 0
                    state['near_last_turn_sign'] = 0
                    state['near_turn_reversals'] = 0
                    state['recovery_frames'] = 0
                    if phase in ('CONFIRM', 'DROP_CONFIRM'):
                        reset_confirmation_samples(state)
                        state['phase_since'] = now
                state['missing_since'] = None

            try:
                if phase == 'HOMING':
                    if now - state['phase_since'] > SERVO_TIMEOUT_SEC:
                        abort_auto(state, '90 DEG HOME TIMEOUT')
                    elif now - state['status_checked'] >= STATUS_INTERVAL_SEC:
                        state['status_checked'] = now
                        s = auto_status()
                        if s is None:
                            abort_auto(state, 'STATUS LOST DURING HOME')
                        elif servo_at(s, 90):
                            set_phase(state, 'APPROACH')

                elif phase == 'APPROACH':
                    if now - state['last_step'] < 0.35:
                        continue
                    elif pickup_ready(errors, pickup_tolerance(state)):
                        print(f'AUTO ALIGNMENT CANDIDATE: error={errors[2]:.2f}px '
                              f'(limit {pickup_tolerance(state):.1f}px)')
                        if checked_command('AUTO ALIGNMENT STOP', robot_b_client.stop):
                            set_phase(state, 'CONFIRM')
                        else:
                            abort_auto(state, 'WHEEL STOP FAILED', True)
                    elif state['auto_steps'] >= AUTO_MAX_STEPS:
                        abort_auto(state, 'PICKUP NAVIGATION PULSE LIMIT REACHED')
                    elif now - state['last_step'] >= STEP_COOLDOWN:
                        outcome = navigation_step(geometry, target, errors, state, auto=True)
                        if outcome in ('near', 'blocked'):
                            abort_auto(state, 'ALIGNMENT CANNOT SAFELY CONTINUE')

                elif phase == 'CONFIRM':
                    decision = confirm_alignment(state, now, errors,
                                                 pickup_tolerance(state),
                                                 AUTO_PICKUP_MAX_RANGE_PX, 'PICKUP')
                    if decision == 'retry':
                        retry_confirmation(state, 'APPROACH')
                    elif decision == 'ready':
                        if AUTO_REQUIRE_CENTER_ZONE and not in_center_zone(geometry):
                            chassis_x = float(geometry['rotation'][0])
                            abort_auto(state, f'CHASSIS OUTSIDE CAMERA CENTRE: '
                                              f'x={chassis_x:.0f}px; REPOSITION WORKSPACE')
                        else:
                            s = auto_status()
                            if not servo_at(s, 90):
                                abort_auto(state, 'SERVO NO LONGER AT 90')
                            elif not checked_command('AUTO LIFT DOWN 134', lambda: robot_b_client.lift_to_angle(134)):
                                abort_auto(state, 'LIFT DOWN COMMAND FAILED', True)
                            else:
                                state['pickup_origin'] = np.asarray(pickup_target, dtype=float).copy()
                                state['locked_target'] = state['pickup_origin'].copy()
                                state['pickup_contact_target'] = np.asarray(target, dtype=float).copy()
                                print('PICKUP CONTACT TARGET LOCKED:', point_tuple(state['pickup_contact_target']), '| RED ORIGIN:', point_tuple(state['pickup_origin']), '| BIAS MM:', PICKUP_SEARCH_OFFSETS_MM[state['pickup_retries']])
                                set_phase(state, 'LOWERING')

                elif phase == 'LOWERING':
                    if now - state['phase_since'] > SERVO_TIMEOUT_SEC:
                        abort_auto(state, 'LOWERING TIMEOUT')
                    elif now - state['status_checked'] >= STATUS_INTERVAL_SEC:
                        state['status_checked'] = now
                        s = auto_status()
                        if s is None:
                            abort_auto(state, 'STATUS LOST DURING LOWERING')
                        elif servo_at(s, 134):
                            if s.get('MAGNET') != 'OFF':
                                abort_auto(state, 'UNEXPECTED MAGNET STATE AT PICKUP')
                            else:
                                set_phase(state, 'PICKUP_CONTACT')

                elif phase == 'PICKUP_CONTACT':
                    # Already aligned and locked before lowering. No second pixel gate.
                    aim = state.get('pickup_contact_target')
                    if now - state['phase_since'] >= PICKUP_CONTACT_TIMEOUT_SEC:
                        abort_auto(state, 'PICKUP CONTACT POSE/STATUS LOST - MAGNET OFF')
                    elif geometry is None or aim is None:
                        state['confirm_samples'].clear()
                    elif now - state['phase_since'] >= 0.35:
                        state['confirm_samples'].append(now)
                        if len(state['confirm_samples']) < 3:
                            continue
                        status = auto_status()
                        if not servo_at(status, 134) or status.get('MAGNET') != 'OFF':
                            abort_auto(state, 'CONTACT SERVO/MAGNET STATUS INVALID')
                        elif not checked_command('CONTACT WHEELS STOP', robot_b_client.stop):
                            abort_auto(state, 'CONTACT STOP FAILED', True)
                        elif not checked_command('AUTO MAGNET ON', robot_b_client.magnet_on):
                            abort_auto(state, 'MAGNET ON FAILED', True)
                        else:
                            print('PICKUP CONTACT READY | PREALIGN LOCK RETAINED | NO SECOND POSITION GATE')
                            set_phase(state, 'MAGNETIZING')
                            print(f'AUTO MAGNET ON: WAIT {MAGNET_SETTLE_SEC:.1f}s BEFORE RAISING')

                elif phase == 'MAGNETIZING':
                    if now - state['phase_since'] >= MAGNET_SETTLE_SEC:
                        s = auto_status()
                        if s is None or s.get('MAGNET') != 'ON':
                            abort_auto(state, 'MAGNET ON NOT CONFIRMED')
                        elif not checked_command('AUTO LIFT UP 65', robot_b_client.lift_up):
                            abort_auto(state, 'LIFT UP COMMAND FAILED', True)
                        else:
                            set_phase(state, 'RAISING')

                elif phase == 'RAISING':
                    if now - state['phase_since'] > SERVO_TIMEOUT_SEC:
                        abort_auto(state, 'RAISING TIMEOUT - CHECK LOAD')
                    elif now - state['status_checked'] >= STATUS_INTERVAL_SEC:
                        state['status_checked'] = now
                        s = auto_status()
                        if s is None:
                            abort_auto(state, 'STATUS LOST DURING RAISING')
                        elif s.get('MAGNET') != 'ON':
                            abort_auto(state, 'MAGNET UNEXPECTEDLY OFF')
                        elif servo_at(s, 65):
                            if not checked_command('AUTO PICKUP WHEEL STOP', robot_b_client.stop):
                                abort_auto(state, 'WHEEL STOP FAILED', True)
                            else:
                                state['missing_since'] = None
                                state['recovery_frames'] = 0
                                set_phase(state, 'VERIFY_PICKUP')
                                print('AUTO VERIFY PICKUP | BACKTRACK THEN CHECK ORIGINAL RED ROI')

                elif phase == 'VERIFY_PICKUP':
                    if now - state['phase_since'] > PICKUP_VERIFY_TIMEOUT_SEC:
                        abort_auto(state, 'PICKUP PRECHECK INCONCLUSIVE')
                    elif now - state['phase_since'] >= PICKUP_VERIFY_SETTLE_SEC:
                        origin = state['pickup_origin']
                        if origin is None:
                            abort_auto(state, 'PICKUP ORIGIN MISSING')
                            continue
                        status = auto_status()
                        if not servo_at(status, 65) or status.get('MAGNET') != 'ON':
                            abort_auto(state, 'PICKUP VERIFY STATUS INVALID')
                        elif not reverse_clearance(geometry, a_center, AUTO_CONFIG['a_robot_clearance_px']):
                            abort_auto(state, 'VERIFY BACK PATH TOO CLOSE TO IMAGE EDGE / A')
                        else:
                            state['verify_start_magnet'] = np.asarray(geometry['magnet'], dtype=float).copy()
                            state['verify_start_rotation'] = np.asarray(geometry['rotation'], dtype=float).copy()
                            state['verify_forward'] = np.asarray(geometry['forward'], dtype=float).copy()
                            state['verify_before_red'] = None
                            state['verify_back_steps'] = 0
                            state['verify_last_step'] = now
                            set_phase(state, 'VERIFY_BACK')

                elif phase == 'VERIFY_BACK':
                    if now-state['phase_since'] > VERIFY_BACK_TIMEOUT_SEC:
                        abort_auto(state, 'VERIFY BACK TIMEOUT')
                        continue
                    if now-state['verify_last_step'] < VERIFY_BACK_SETTLE_SEC:
                        continue
                    delta = np.asarray(geometry['magnet'])-state['verify_start_magnet']
                    chassis_delta = np.asarray(geometry['rotation'])-state['verify_start_rotation']
                    backward = -float(np.dot(chassis_delta, state['verify_forward']))
                    print(f'VERIFY BACK | chassis back={backward:.1f}px | magnet shift={np.linalg.norm(delta):.1f}px | pulses={state["verify_back_steps"]}')
                    clear, gap, required, radius = original_roi_clearance(geometry, state['pickup_origin'], state['verify_forward'])
                    # Extend only while A is visible; retain the old limit otherwise.
                    limit = verify_back_limit(delta, chassis_delta, state['verify_back_steps'], a_center)
                    if (np.linalg.norm(delta) > VERIFY_BACK_MAX_PX or np.linalg.norm(chassis_delta) > VERIFY_BACK_MAX_PX
                            or backward < -5.0):
                        abort_auto(state, 'VERIFY BACK MOTION OUT OF BOUNDS')
                    elif (clear and backward >= VERIFY_BACK_MIN_PX) or limit:
                        if checked_command('VERIFY BACK WHEELS STOP', robot_b_client.stop):
                            state['verify_observe_rotation'] = np.asarray(geometry['rotation'], dtype=float).copy()
                            state['verify_observe_magnet'] = np.asarray(geometry['magnet'], dtype=float).copy()
                            state['verify_roi_radius'] = radius
                            state['verify_full_clear'] = bool(clear and backward >= VERIFY_BACK_MIN_PX)
                            print(f'VERIFY BACK STOPPED | back={backward:.1f}px | gap={gap:.1f}px | required={required:.1f}px | radius={radius:.1f}px | full_clear={state["verify_full_clear"]} | limit={limit}')
                            set_phase(state, 'VERIFY_OBSERVE')
                        else:
                            abort_auto(state, 'VERIFY BACK STOP FAILED', True)
                    elif not reverse_clearance(geometry, a_center, AUTO_CONFIG['a_robot_clearance_px']):
                        abort_auto(state, 'VERIFY BACK PATH TOO CLOSE TO IMAGE EDGE / A')
                    else:
                        status = auto_status()
                        if not servo_at(status, 65) or status.get('MAGNET') != 'ON':
                            abort_auto(state, 'VERIFY BACK STATUS INVALID')
                        else:
                            send_pulse(-DRIVE_PWM, -DRIVE_PWM, VERIFY_BACK_PULSE_SEC)
                            state['verify_back_steps'] += 1
                            state['verify_last_step'] = time.monotonic()

                elif phase == 'VERIFY_OBSERVE':
                    if now-state['phase_since'] > PICKUP_VERIFY_TIMEOUT_SEC:
                        abort_auto(state, 'PICKUP MOTION VISION INCONCLUSIVE - INSPECT LOAD')
                        continue
                    if now-state['phase_since'] < PICKUP_VERIFY_SETTLE_SEC:
                        continue
                    if (np.linalg.norm(np.asarray(geometry['rotation']) - state['verify_observe_rotation']) > 8.0
                            or np.linalg.norm(np.asarray(geometry['magnet']) - state['verify_observe_magnet']) > 8.0):
                        abort_auto(state, 'VERIFY OBSERVE POSE CHANGED - INSPECT LOAD')
                        continue
                    kind, red_fraction, full_clear, gap, required = observe_pickup_roi(state, geometry, mask, current_groups)
                    if state.get('verify_kind') != kind:
                        print(f'VERIFY ORIGINAL ROI | red={red_fraction} | result={kind} | gap={gap:.1f}px | required={required:.1f}px | full_clear={full_clear}')
                    if not stable_pickup_observation(state, kind, now):
                        continue
                    if kind == 'AMBIGUOUS':
                        continue  # keep stationary until positive evidence or timeout
                    status = auto_status()
                    if not servo_at(status, 65) or status.get('MAGNET') != 'ON':
                        abort_auto(state, 'PICKUP OBSERVATION STATUS INVALID')
                    elif kind == 'STILL_ON_TABLE':
                        if state['pickup_retries'] >= PICKUP_MAX_RETRIES:
                            abort_auto(state, 'PICKUP SEARCH LIMIT - INSPECT LOAD')
                        elif not retry_release_clear(geometry, current_groups):
                            abort_auto(state, 'RETRY LOWER AREA NOT CLEAR')
                        else:
                            if state['pickup_retries'] == 0:
                                state['retry_first_origin'] = np.asarray(state['pickup_origin'], dtype=float).copy()
                            state['pickup_retries'] += 1
                            state['retry_release_anchor'] = np.asarray(geometry['magnet'], dtype=float).copy()
                            print(f'STATIONARY ORIGINAL RED | SEARCH RETRY {state["pickup_retries"]}/{PICKUP_MAX_RETRIES}')
                            if checked_command('RETRY LOWER TO CLEAR TABLE 134', lambda: robot_b_client.lift_to_angle(134)):
                                set_phase(state, 'RETRY_LOWER')
                            else:
                                abort_auto(state, 'RETRY LOWER FAILED', True)
                    else:
                        print('PICKUP INFERRED | ' + ('ORIGINAL ROI CLEAR AND EMPTY' if kind == 'ORIGIN_CLEAR_EMPTY' else 'RED MOVED WITH B') + ' | NOT A LOAD SENSOR')
                        state['turn_target_forward'] = None
                        state['turn_steps'] = 0
                        state['drop_realign_attempts'] = 0
                        state['turn_last_step'] = 0.0
                        state['turn_stable_since'] = None
                        state['locked_target'] = None
                        state['locked_steps'] = 0
                        state['lock_start_magnet'] = None
                        set_phase(state, 'TURN_TO_D')

                elif phase == 'RETRY_LOWER':
                    if now - state['phase_since'] > SERVO_TIMEOUT_SEC:
                        abort_auto(state, 'RETRY LOWER TIMEOUT')
                    elif now - state['status_checked'] >= STATUS_INTERVAL_SEC:
                        state['status_checked'] = now
                        s = auto_status()
                        if s is None or s.get('MAGNET') != 'ON':
                            abort_auto(state, 'RETRY LOWER STATUS INVALID')
                        elif servo_at(s, 134):
                            if not retry_release_clear(geometry, current_groups, state['retry_release_anchor']):
                                abort_auto(state, 'RETRY CONTACT POSITION NOT VERIFIED')
                            elif checked_command('RETRY MAGNET OFF AT TABLE', robot_b_client.magnet_off):
                                set_phase(state, 'RETRY_RELEASE')
                            else:
                                abort_auto(state, 'RETRY MAGNET OFF FAILED', True)

                elif phase == 'RETRY_RELEASE':
                    if now - state['phase_since'] >= MAGNET_RELEASE_SETTLE_SEC:
                        s = auto_status()
                        if not servo_at(s, 134) or s.get('MAGNET') != 'OFF':
                            abort_auto(state, 'RETRY RELEASE STATUS INVALID')
                        elif checked_command('RETRY HOME 90', robot_b_client.lift_home):
                            set_phase(state, 'RETRY_HOME')
                        else:
                            abort_auto(state, 'RETRY HOME FAILED', True)

                elif phase == 'RETRY_HOME':
                    if now - state['phase_since'] > SERVO_TIMEOUT_SEC:
                        abort_auto(state, 'RETRY HOME TIMEOUT')
                    elif now - state['status_checked'] >= STATUS_INTERVAL_SEC:
                        state['status_checked'] = now
                        s = auto_status()
                        if s is None or s.get('MAGNET') != 'OFF':
                            abort_auto(state, 'RETRY HOME STATUS INVALID')
                        elif servo_at(s, 90):
                            state['locked_target'] = None
                            state['lock_start_magnet'] = None
                            state['locked_steps'] = 0
                            set_phase(state, 'RETRY_REACQUIRE')

                elif phase == 'RETRY_REACQUIRE':
                    if now - state['phase_since'] > RETRY_REACQUIRE_TIMEOUT_SEC:
                        abort_auto(state, 'RETRY TARGET NOT FOUND IN W - INSPECT')
                    else:
                        # Exactly one block, current pose, bounded displacement from
                        # the last observed attempt; no stale target navigation.
                        inside = [np.asarray(g['center'], dtype=float) for g in current_groups if inside_w(g, zone)]
                        matches = [pt for pt in inside if state['pickup_origin'] is not None
                                   and np.linalg.norm(pt-state['pickup_origin']) <= RETRY_REACQUIRE_RADIUS_PX]
                        clear = (geometry is not None and len(inside) == 1 and len(matches) == 1
                                 and not a_near_handoff(a_center, matches[0], zone, AUTO_CONFIG['a_robot_clearance_px']))
                        if clear:
                            anchor = state.get('retry_candidate_anchor')
                            if anchor is None or np.linalg.norm(matches[0]-anchor) > RETRY_REACQUIRE_STABILITY_PX:
                                state['retry_candidate_anchor'] = matches[0].copy()
                                state['verify_kind'] = None
                        else:
                            state['retry_candidate_anchor'] = None
                            state['verify_kind'] = None
                        if now-state['retry_last_log'] >= 1.0:
                            print(f'RETRY SCAN | W={len(inside)} | pose={geometry is not None} | nearby={len(matches)} | clear={clear}')
                            state['retry_last_log'] = now
                        if stable_pickup_observation(state, 'PRESENT' if clear else 'AMBIGUOUS', now) and clear:
                            status = auto_status()
                            if not servo_at(status, 90) or status.get('MAGNET') != 'OFF':
                                abort_auto(state, 'RETRY REACQUIRE STATUS INVALID')
                                continue
                            selected_anchor = matches[0].copy()
                            state['pickup_offset'] = search_offset_pixels(geometry, state['pickup_retries'])
                            f, l = PICKUP_SEARCH_OFFSETS_MM[state['pickup_retries']]
                            print(f'SEARCH OFFSET | forward={f:+.1f}mm left={l:+.1f}mm | image={state["pickup_offset"]} | tolerance={pickup_tolerance(state):.1f}px')
                            state['auto_steps'] = 0  # bounded per attempt; overall time cap remains
                            selection_revision += 1
                            state['active_revision'] = selection_revision
                            state['locked_target'] = None
                            state['lock_start_magnet'] = None
                            state['locked_steps'] = 0
                            state['confirm_retries'] = 0
                            state['near_best_error'] = None
                            state['near_no_progress'] = 0
                            state['near_last_observation_step'] = None
                            state['near_last_turn_sign'] = 0
                            state['near_turn_reversals'] = 0
                            state['last_step'] = now
                            print('RETRY TARGET REACQUIRED:', point_tuple(selected_anchor))
                            set_phase(state, 'APPROACH')

                elif phase == 'TURN_TO_D':
                    if geometry is None:
                        continue
                    s = auto_status()
                    if not servo_at(s, 65) or s.get('MAGNET') != 'ON':
                        abort_auto(state, 'TURN UNSAFE: LIFT/MAGNET STATUS CHANGED')
                    elif state['drop_snapshot'] is None:
                        abort_auto(state, 'DROP TARGET NOT SET')
                    else:
                        nav = calculate_navigation_error(geometry, state['drop_snapshot'])
                        if nav is None:
                            abort_auto(state, 'DROP GEOMETRY UNREACHABLE')
                            continue
                        err, travel = nav
                        if drop_ready(calculate_error(geometry, state['drop_snapshot'])):
                            state['near_best_error'] = None
                            state['near_no_progress'] = 0
                            state['near_last_turn_sign'] = 0
                            state['near_turn_reversals'] = 0
                            state['near_last_observation_step'] = None
                            set_phase(state, 'TRANSPORT')
                            continue
                        if abs(err) <= TURN_90_TOLERANCE_DEG:
                            if state['turn_stable_since'] is None:
                                state['turn_stable_since'] = now
                                print(f'D HEADING ALIGNMENT CANDIDATE | error={err:+.1f}deg')
                            elif now - state['turn_stable_since'] >= TURN_90_CONFIRM_SEC:
                                if checked_command('D HEADING WHEEL STOP', robot_b_client.stop):
                                    print(f'D HEADING COMPLETE | error={err:+.1f}deg')
                                    state['transport_steps'] = 0
                                    state['near_best_error'] = None
                                    state['near_no_progress'] = 0
                                    state['near_last_observation_step'] = None
                                    state['near_last_turn_sign'] = 0
                                    state['near_turn_reversals'] = 0
                                    state['confirm_retries'] = 0
                                    state['last_step'] = 0.0
                                    set_phase(state, 'TRANSPORT')
                                else:
                                    abort_auto(state, 'TURN STOP FAILED', True)
                        else:
                            state['turn_stable_since'] = None
                            if state['turn_steps'] >= TURN_90_MAX_STEPS:
                                abort_auto(state, 'D HEADING TURN STEP LIMIT')
                            elif now - state['turn_last_step'] >= TURN_90_COOLDOWN_SEC:
                                duration = (0.150 if abs(err) > 22.0 else
                                            0.070 if abs(err) > 7.0 else 0.030)
                                # Positive error means right; negative means left correction.
                                left, right = ((TURN_PWM, -TURN_PWM) if err > 0 else
                                               (-TURN_PWM, TURN_PWM))
                                print(f'AUTO TURN TO D | direction={"RIGHT" if err > 0 else "LEFT"} | remaining={err:+.1f}deg '
                                      f'| pulse={duration * 1000:.0f}ms')
                                send_pulse(left, right, duration)
                                state['turn_last_step'] = time.monotonic()
                                state['turn_steps'] += 1

                elif phase == 'TRANSPORT':
                    if geometry is None or target is None or errors is None:
                        continue
                    if now - state['last_step'] < STEP_COOLDOWN:
                        continue
                    if drop_ready(errors):
                        if checked_command('BOX ARRIVAL WHEELS STOP', robot_b_client.stop):
                            set_phase(state, 'DROP_CONFIRM')
                        else:
                            abort_auto(state, 'DROP WHEEL STOP FAILED', True)
                        continue
                    if state['transport_steps'] >= TRANSPORT_MAX_STEPS:
                        abort_auto(state, 'TRANSPORT STEP LIMIT')
                        continue
                    s = auto_status()
                    if not servo_at(s, 65) or s.get('MAGNET') != 'ON':
                        abort_auto(state, 'TRANSPORT LIFT/MAGNET STATUS INVALID')
                        continue
                    outcome = navigation_step(geometry, target, errors, state, auto=True,
                                              required_servo=65, max_heading_deg=170.0, purpose='drop')
                    if outcome == 'moved':
                        state['transport_steps'] += 1
                    elif outcome in ('near', 'blocked'):
                        abort_auto(state, f'BOX TRANSPORT BLOCKED | error={errors[2]:.1f}px | outcome={outcome}')

                elif phase == 'DROP_CONFIRM':
                    if errors is None:
                        continue
                    if not drop_release_ready(errors):
                        set_phase(state, 'TRANSPORT')
                        continue
                    if now - state['phase_since'] < DROP_CONFIRM_SEC:
                        continue
                    if not drop_ready(errors):
                        set_phase(state, 'TRANSPORT')
                        continue
                    if AUTO_REQUIRE_CENTER_ZONE and not in_center_zone(geometry):
                        abort_auto(state, 'DROP OUTSIDE CAMERA CENTRE ZONE')
                    elif REQUIRE_DROP_CONFIRM_KEY:
                        set_phase(state, 'WAIT_DROP_CONFIRM')
                    else:
                        begin_drop(state, geometry, errors, recover_status=True)

                elif phase == 'WAIT_DROP_CONFIRM':
                    # Stay stopped, magnet ON. P is handled by keyboard branch.
                    # Do not silently release on timeout or loss of vision.
                    if now - state['phase_since'] > 30.0:
                        abort_auto(state, 'DROP CONFIRMATION NOT RECEIVED WITHIN 30s')
                    elif errors is not None and not drop_ready(errors):
                        abort_auto(state, 'DROP POSITION DRIFTED BEFORE CONFIRMATION')

                elif phase == 'DROP_LOWER':
                    if now - state['phase_since'] > SERVO_TIMEOUT_SEC:
                        abort_auto(state, 'DROP LOWERING TIMEOUT')
                    elif now - state['status_checked'] >= STATUS_INTERVAL_SEC:
                        state['status_checked'] = now
                        s = auto_status()
                        if s is None:
                            abort_auto(state, 'DROP LOWER STATUS LOST')
                        elif s.get('MAGNET') != 'ON':
                            abort_auto(state, 'MAGNET OFF DURING DROP LOWER')
                        elif servo_at(s, 134):
                            set_phase(state, 'DROP_SETTLE')
                            print(f'DROP LOWER COMPLETE; WAIT {DROP_SETTLE_SEC:.1f}s')

                elif phase == 'DROP_SETTLE':
                    if now - state['phase_since'] < DROP_SETTLE_SEC:
                        continue
                    if geometry is None or errors is None:
                        if now - state['phase_since'] >= DROP_CONFIRM_TIMEOUT_SEC:
                            abort_auto(state, 'DROP CONTACT VISION LOST - KEEP MAGNET ON')
                        continue
                    # No repeat precision gate. Still require live pose inside box
                    # tolerance before releasing, and confirmed servo/magnet state.
                    if not drop_release_ready(errors) or (AUTO_REQUIRE_CENTER_ZONE and not in_center_zone(geometry)):
                        print(f'BOX RELEASE ERROR | forward={errors[0]:+.2f}px | lateral={errors[1]:+.2f}px | distance={errors[2]:.2f}px')
                        if (state['drop_realign_attempts'] >= DROP_REALIGN_MAX
                                or a_center is None or not in_center_zone(geometry)
                                or np.linalg.norm(a_center - np.asarray(geometry['rotation'])) < AUTO_CONFIG['a_robot_clearance_px']):
                            abort_auto(state, 'BOX RELEASE OUTSIDE SAFE REGION - KEEP MAGNET ON')
                            continue
                        s = auto_status()
                        if not servo_at(s, 134) or s.get('MAGNET') != 'ON':
                            abort_auto(state, 'DROP REALIGN STATUS INVALID', True)
                        elif not checked_command('DROP REALIGN WHEELS STOP', robot_b_client.stop):
                            abort_auto(state, 'DROP REALIGN STOP FAILED', True)
                        elif checked_command('DROP REALIGN LIFT UP 65 - MAGNET ON', robot_b_client.lift_up):
                            state['drop_realign_attempts'] += 1
                            print(f'DROP REALIGN {state["drop_realign_attempts"]}/{DROP_REALIGN_MAX}')
                            set_phase(state, 'DROP_REALIGN_RAISE')
                        else:
                            abort_auto(state, 'DROP REALIGN LIFT COMMAND FAILED', True)
                        continue
                    s = auto_status()
                    if not servo_at(s, 134) or s.get('MAGNET') != 'ON':
                        abort_auto(state, 'DROP NOT READY TO RELEASE')
                    elif checked_command('AUTO MAGNET OFF - RELEASING BLOCK', robot_b_client.magnet_off):
                        set_phase(state, 'DROP_RELEASE')
                    else:
                        abort_auto(state, 'MAGNET OFF COMMAND FAILED', True)

                elif phase == 'DROP_REALIGN_RAISE':
                    if now - state['phase_since'] > SERVO_TIMEOUT_SEC:
                        abort_auto(state, 'DROP REALIGN LIFT TIMEOUT')
                    elif now - state['status_checked'] >= STATUS_INTERVAL_SEC:
                        state['status_checked'] = now
                        s = auto_status()
                        if s.get('MAGNET') != 'ON':
                            abort_auto(state, 'DROP REALIGN MAGNET NOT ON', True)
                        elif servo_at(s, 65) and geometry is not None and a_center is not None:
                            state['last_step'] = now
                            state['missing_since'] = None
                            state['recovery_frames'] = 0
                            # Keep original transport pulse budget; no unlimited retries.
                            set_phase(state, 'TRANSPORT')

                elif phase == 'DROP_RELEASE':
                    if now - state['phase_since'] >= MAGNET_RELEASE_SETTLE_SEC:
                        s = auto_status()
                        if s is None or s.get('MAGNET') != 'OFF':
                            abort_auto(state, 'MAGNET OFF NOT CONFIRMED')
                        elif checked_command('AUTO LIFT HOME 90', robot_b_client.lift_home):
                            set_phase(state, 'DROP_HOME')
                        else:
                            abort_auto(state, 'DROP HOME COMMAND FAILED', True)

                elif phase == 'DROP_HOME':
                    if now - state['phase_since'] > SERVO_TIMEOUT_SEC:
                        abort_auto(state, 'DROP HOME TIMEOUT')
                    elif now - state['status_checked'] >= STATUS_INTERVAL_SEC:
                        state['status_checked'] = now
                        s = auto_status()
                        if s is None:
                            abort_auto(state, 'DROP HOME STATUS LOST')
                        elif servo_at(s, 90) and s.get('MAGNET') == 'OFF':
                            if checked_command('AUTO FINAL WHEEL STOP', robot_b_client.stop):
                                set_phase(state, 'DONE')
                                print('AUTO DELIVERY COMPLETE: MAGNET OFF, LIFT HOME 90')
                                print('VISUALLY CONFIRM BLOCK AT THE SELECTED DROP POINT')
                            else:
                                abort_auto(state, 'FINAL STOP FAILED', True)
            except AutoStatusUnavailable:
                if not recover_auto_status():
                    abort_auto(state, 'B STATUS RECOVERY FAILED', True)
                else:
                    # Re-enter the same phase using a newly captured frame and a fresh status read.
                    state['status_checked'] = 0.0
                    state['last_step'] = time.monotonic()
                    state['verify_last_step'] = state['last_step']
                    state['turn_last_step'] = state['last_step']
                    state['turn_stable_since'] = None
                    state['verify_kind'] = None
                    state['verify_since'] = None
                    state['verify_frames'] = 0
                    reset_confirmation_samples(state)
                    state['drop_nav_samples'] = []
                continue
            except Exception as exc:
                abort_auto(state, f'COMMAND/NETWORK ERROR: {exc}', True)

            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                abort_auto(state, 'WINDOW CLOSED')
                break
    finally:
        # Never automatically de-energize the magnet: the robot may hold a block.
        checked_command('EXIT WHEEL STOP', robot_b_client.stop)
        checked_command('EXIT LIFT STOP (HOLD)', robot_b_client.lift_stop)
        camera.release()
        cv2.destroyAllWindows()
        print('AUTO DELIVERY TEST EXITED; MAGNET STATE UNCHANGED')


if __name__ == '__main__':
    main()
