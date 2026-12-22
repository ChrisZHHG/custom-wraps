"""Panel layout of the Model Y 2025+ Standard template.

Panel numbers match Panel_Map.png. The part names come from the Tesla
example wraps: the front of the car is at the top of the image, side
panels have the roofline toward the image center, and the rear is at the
bottom.
"""
import os

import numpy as np

TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "..", "modely-2025-base", "template.png")

FRONT_BUMPER = 1
HOOD = 2
FENDER_L, FENDER_R = 3, 4
MIRROR_L, MIRROR_R = 5, 6
FRONT_DOOR_L, FRONT_DOOR_R = 7, 8
ROOF_RAIL_L, ROOF_RAIL_R = 9, 10
REAR_DOOR_L, REAR_DOOR_R = 11, 12
QUARTER_L, QUARTER_R = 13, 14
REAR_CORNER_L = 15
LIFTGATE = 16
REAR_CORNER_R = 17
REAR_BUMPER = 18

LEFT_SIDE = (FENDER_L, FRONT_DOOR_L, REAR_DOOR_L, QUARTER_L, REAR_CORNER_L)
RIGHT_SIDE = (FENDER_R, FRONT_DOOR_R, REAR_DOOR_R, QUARTER_R, REAR_CORNER_R)

SIDE_FRONT_Y, SIDE_LENGTH = 100.0, 875.0
SIDE_TOP_X_LEFT, SIDE_HEIGHT = 330.0, 180.0
SIDE_TOP_X_RIGHT = 694.0

HOOD_FRONT_Y, HOOD_LENGTH = 103.0, 202.0
CENTER_X = 511.0


def side_fields(t):
    """Car-space coordinates on both sides.

    u runs from the front (0) to the rear (1); v runs from the beltline (0)
    down to the rocker (1). Both sides share the same u and v, so a scene
    drawn in (u, v) is mirrored left to right like a real livery.
    """
    left = t.mask(*LEFT_SIDE)
    right = t.mask(*RIGHT_SIDE)
    u = np.clip((t.y - SIDE_FRONT_Y) / SIDE_LENGTH, 0.0, 1.0)
    v_left = (SIDE_TOP_X_LEFT - t.x) / SIDE_HEIGHT
    v_right = (t.x - SIDE_TOP_X_RIGHT) / SIDE_HEIGHT
    v = np.clip(np.where(t.x < CENTER_X, v_left, v_right), 0.0, 1.0)
    return left, right, u, v


def side_to_image(u, v, left=True):
    """Image (x, y) of a car-space point on the left or right side."""
    y = SIDE_FRONT_Y + u * SIDE_LENGTH
    x = SIDE_TOP_X_LEFT - v * SIDE_HEIGHT if left else SIDE_TOP_X_RIGHT + v * SIDE_HEIGHT
    return x, y


def hood_fields(t):
    """Hood coordinates: a from the nose (0) to the windshield (1), b across (-1..1)."""
    a = (t.y - HOOD_FRONT_Y) / HOOD_LENGTH
    b = (t.x - CENTER_X) / 135.0
    return a, b
