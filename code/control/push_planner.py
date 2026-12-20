
"""Robot A - push planner.

Supports two independent workspace layouts:

1. RECTANGLE: legacy A -> H handover
   data/zones_rectangle.json

2. CIRCLE: central shared workspace W
   data/zones_circle.json

This module performs geometry and vision planning only.
It NEVER sends motor commands.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

RECTANGLE_FILE = ROOT / "data" / "zones_rectangle.json"
CIRCLE_FILE = ROOT / "data" / "zones_circle.json"

MIN_RED_AREA = 120
CIRCLE_MARGIN_PX = 8


# ============================================================
# 1. RECTANGLE MODE - KEEP THE ORIGINAL WORKING BEHAVIOUR
# ============================================================

def h_zone(width, height):
    """Load the original rectangular H zone."""

    data = json.loads(
        RECTANGLE_FILE.read_text(encoding="utf-8")
    )

    values = data["zones"]["H"]

    if (
        len(values) != 4
        or any(
            not isinstance(v, (int, float))
            or not 0 <= v <= 1
            for v in values
        )
    ):
        raise ValueError(
            "Invalid H zone in zones_rectangle.json"
        )

    x1, y1, x2, y2 = values

    rect = (
        round(x1 * width),
        round(y1 * height),
        round(x2 * width),
        round(y2 * height),
    )

    if rect[0] >= rect[2] or rect[1] >= rect[3]:
        raise ValueError("Invalid H rectangle")

    return rect


def find_red_group(mask, zone):
    """Original red-group detector outside rectangular H."""

    candidate = mask.copy()

    x1, y1, x2, y2 = zone
    candidate[y1:y2, x1:x2] = 0

    contours, _ = cv2.findContours(
        candidate,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    valid = [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= MIN_RED_AREA
    ]

    if not valid:
        return None, []

    good = np.zeros_like(mask)

    cv2.drawContours(
        good, valid, -1, 255, cv2.FILLED
    )

    m = cv2.moments(good, binaryImage=True)

    if m["m00"] <= 0:
        return None, []

    center = (
        m["m10"] / m["m00"],
        m["m01"] / m["m00"],
    )

    boxes = [
        cv2.boundingRect(c)
        for c in valid
    ]

    return center, boxes


def plan(center, zone, backoff_px):
    """Original plan toward rectangular H."""

    if center is None:
        return None

    gx = (zone[0] + zone[2]) / 2
    gy = (zone[1] + zone[3]) / 2

    dx = gx - center[0]
    dy = gy - center[1]

    norm = math.hypot(dx, dy)

    if norm < 1:
        return None

    ux = dx / norm
    uy = dy / norm

    prep = (
        center[0] - backoff_px * ux,
        center[1] - backoff_px * uy,
    )

    heading = math.degrees(
        math.atan2(uy, ux)
    )

    return prep, (gx, gy), heading


# ============================================================
# 2. CIRCLE MODE - CENTRAL WORKSPACE W
# ============================================================

def w_zone(width, height):
    """
    Load circular workspace W.

    Expected zones_circle.json:

    {
      "version": 2,
      "workspace": {
        "shape": "circle",
        "cx": 0.5,
        "cy": 0.5,
        "radius": 0.2
      }
    }

    cx: fraction of image width
    cy: fraction of image height
    radius: fraction of shorter image dimension

    Returns:
        (cx_px, cy_px, radius_px)
    """

    if not CIRCLE_FILE.exists():
        raise FileNotFoundError(
            f"Circle workspace not found: {CIRCLE_FILE}"
        )

    data = json.loads(
        CIRCLE_FILE.read_text(encoding="utf-8")
    )

    workspace = data["workspace"]

    if workspace.get("shape") != "circle":
        raise ValueError(
            "Workspace must have shape='circle'"
        )

    cx = float(workspace["cx"])
    cy = float(workspace["cy"])
    radius = float(workspace["radius"])

    if not all(
        math.isfinite(v) for v in (cx, cy, radius)
    ):
        raise ValueError("Invalid circle values")

    if not (
        0 < cx < 1
        and 0 < cy < 1
        and 0 < radius < 0.5
    ):
        raise ValueError(
            "Circle coordinates must be normalized"
        )

    center_x = round(cx * width)
    center_y = round(cy * height)
    radius_px = round(
        radius * min(width, height)
    )

    if radius_px <= CIRCLE_MARGIN_PX:
        raise ValueError("Circle radius too small")

    if (
        center_x - radius_px < 0
        or center_y - radius_px < 0
        or center_x + radius_px >= width
        or center_y + radius_px >= height
    ):
        raise ValueError(
            "Circular workspace extends outside image"
        )

    return (
        center_x,
        center_y,
        radius_px,
    )


def point_inside_circle(point, zone, margin=0):
    """Check whether a point is inside the circle."""

    if point is None:
        return False

    cx, cy, radius = zone

    usable_radius = radius - margin

    if usable_radius <= 0:
        return False

    return (
        math.hypot(
            point[0] - cx,
            point[1] - cy
        ) <= usable_radius
    )


def box_inside_circle(box, zone, margin=CIRCLE_MARGIN_PX):
    """
    A rectangular bounding box is fully inside W
    only when all four corners are inside W.
    """

    x, y, w, h = box

    corners = (
        (x, y),
        (x + w, y),
        (x, y + h),
        (x + w, y + h),
    )

    return all(
        point_inside_circle(p, zone, margin)
        for p in corners
    )


def block_inside_circle(block, zone):
    """
    Accept either:
        {"box": (x, y, w, h)}
    or:
        (x, y, w, h)
    """

    if block is None:
        return False

    if isinstance(block, dict):
        box = block.get("box")
    else:
        box = block

    if box is None:
        return False

    return box_inside_circle(box, zone)


def find_red_outside_circle(mask, zone):
    """
    Find all visible red contours not fully inside W.

    Returns:
        center: area-weighted centroid
        boxes: list of bounding rectangles

    NOTE:
    Multiple contours are NOT automatically one
    physically pushable group.

    Group separation is handled by auto_push_task.
    """

    if mask is None:
        return None, []

    binary = np.where(
        mask > 0, 255, 0
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    selected = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < MIN_RED_AREA:
            continue

        box = cv2.boundingRect(contour)

        # Ignore blocks fully delivered into W.
        if box_inside_circle(box, zone):
            continue

        selected.append(contour)

    if not selected:
        return None, []

    selected_mask = np.zeros_like(
        binary, dtype=np.uint8
    )

    cv2.drawContours(
        selected_mask,
        selected,
        -1,
        255,
        cv2.FILLED
    )

    m = cv2.moments(
        selected_mask,
        binaryImage=True
    )

    if m["m00"] <= 0:
        return None, []

    center = (
        m["m10"] / m["m00"],
        m["m01"] / m["m00"]
    )

    boxes = [
        cv2.boundingRect(c)
        for c in selected
    ]

    return center, boxes


def plan_circle(
    center,
    zone,
    backoff_px,
    width=None,
    height=None
):
    """
    Plan a straight push from a red group toward
    the center of circular workspace W.

    Returns:
        (preparation_point, goal, heading_degrees)

    The preparation point is on the opposite side
    of the red group from W.

    If width and height are supplied, refuse
    preparation points outside the safe image area.

    This is geometric planning, NOT collision-free
    motion planning.
    """

    if center is None:
        return None

    cx, cy, radius = zone

    dx = cx - center[0]
    dy = cy - center[1]

    distance = math.hypot(dx, dy)

    if distance < 1:
        return None

    # Already inside W: don't create another push.
    if point_inside_circle(center, zone):
        return None

    ux = dx / distance
    uy = dy / distance

    prep = (
        center[0] - backoff_px * ux,
        center[1] - backoff_px * uy,
    )

    goal = (cx, cy)

    heading = math.degrees(
        math.atan2(uy, ux)
    )

    if width is not None and height is not None:
        if not (
            0 <= prep[0] < width
            and 0 <= prep[1] < height
        ):
            return None

    return prep, goal, heading

# ============================================================
# 3. SHARED GEOMETRY UTILITIES
# ============================================================

def group_bounds(boxes):
    if not boxes:
        return None

    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[0] + b[2] for b in boxes),
        max(b[1] + b[3] for b in boxes),
    )


def block_clearance(robot, boxes):
    """Distance from robot marker to nearest box."""

    rx = robot["x"]
    ry = robot["y"]

    return min(
        (
            math.hypot(
                max(x - rx, 0, rx - (x + w)),
                max(y - ry, 0, ry - (y + h)),
            )
            for x, y, w, h in boxes
        ),
        default=0,
    )


def path_crosses_blocks(
    start, end, boxes, padding=45
):
    """Original conservative rectangle collision test."""

    bounds = group_bounds(boxes)

    if bounds is None:
        return True

    x1, y1, x2, y2 = bounds

    rect = (
        int(x1 - padding),
        int(y1 - padding),
        int(x2 - x1 + 2 * padding),
        int(y2 - y1 + 2 * padding),
    )

    intersects, _, _ = cv2.clipLine(
        rect,
        tuple(map(int, start)),
        tuple(map(int, end)),
    )

    return bool(intersects)
