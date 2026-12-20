"""134-degree geometry adapter for the single-block Motion V2 task only.
The original experimental geometry helper remains unchanged.
"""
import math
import numpy as np
from test_b_pickup_geometry import (
    get_marker_corners, calculate_geometry as _legacy_geometry,
    draw_geometry, detect_red_groups, point_tuple,
    ROBOT_NAMES, ROBOT_B_ID, MARKER_SIZE_MM,
)

PICKUP_ANGLE = 134

def calculate_geometry(corners, calibration):
    # The legacy helper may use fallback offsets for a new servo angle.
    # Request base pose only; overwrite its predicted magnet with the
    # measured 134-degree marker-relative offsets when available.
    base = dict(calibration)
    for key in ("magnet_reference_servo_deg", "magnet_forward_mm", "magnet_left_mm"):
        base.pop(key, None)
    geometry = _legacy_geometry(corners, base)
    if geometry is None:
        return None
    if calibration.get("magnet_reference_servo_deg") == PICKUP_ANGLE:
        f = float(calibration["magnet_forward_mm"])
        l = float(calibration["magnet_left_mm"])
        if not all(math.isfinite(v) for v in (f, l)):
            raise ValueError("Invalid 134-degree magnet offsets")
        geometry = dict(geometry)
        geometry["magnet"] = (np.asarray(geometry["marker"], dtype=float)
            + f * geometry["px_per_mm_forward"] * np.asarray(geometry["forward"])
            - l * geometry["px_per_mm_right"] * np.asarray(geometry["right"]))
    return geometry
