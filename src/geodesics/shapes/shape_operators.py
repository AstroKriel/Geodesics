## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from enum import Enum

## third-party
import numba

## local
from geodesics.shapes.shape_types import ShapeFn

##
## === DATA TYPES
##


class Axes(Enum):
    """The axes to rotate around; each value is the index of the axis."""

    X = 0
    Y = 1
    Z = 2


##
## === COMBINING SHAPES
## every function in this file returns a new compiled function, and leaves the shapes that it is given as they are.
##


def join_shapes(
    shape_fn_a: ShapeFn,
    shape_fn_b: ShapeFn,
) -> ShapeFn:
    """Keep what is inside either shape."""

    @numba.njit(error_model="numpy")
    def joined_fn(
        x: float,
        y: float,
        z: float,
    ) -> float:
        return min(shape_fn_a(x, y, z), shape_fn_b(x, y, z))

    return joined_fn


def intersect_shapes(
    shape_fn_a: ShapeFn,
    shape_fn_b: ShapeFn,
) -> ShapeFn:
    """Keep what is inside both shapes."""

    @numba.njit(error_model="numpy")
    def intersected_fn(
        x: float,
        y: float,
        z: float,
    ) -> float:
        return max(shape_fn_a(x, y, z), shape_fn_b(x, y, z))

    return intersected_fn


def cut_shape(
    shape_fn: ShapeFn,
    *,
    cutter_fn: ShapeFn,
) -> ShapeFn:
    """Keep what is inside `shape_fn`, but outside `cutter_fn`."""

    @numba.njit(error_model="numpy")
    def cut_fn(
        x: float,
        y: float,
        z: float,
    ) -> float:
        return max(shape_fn(x, y, z), -cutter_fn(x, y, z))

    return cut_fn


##
## === PLACING SHAPES
##


def move_shape(
    shape_fn: ShapeFn,
    *,
    offset: tuple[float, float, float],
) -> ShapeFn:
    """Move a shape by `offset`, without turning it."""
    offset_x, offset_y, offset_z = offset

    @numba.njit(error_model="numpy")
    def moved_fn(
        x: float,
        y: float,
        z: float,
    ) -> float:
        return shape_fn(x - offset_x, y - offset_y, z - offset_z)

    return moved_fn


def rotate_shape(
    shape_fn: ShapeFn,
    *,
    axis: Axes,
    angle_degrees: float,
) -> ShapeFn:
    """Rotate a shape around an axis through the origin; a positive angle is anticlockwise when the axis points at the viewer."""
    cos_angle = math.cos(math.radians(angle_degrees))
    sin_angle = math.sin(math.radians(angle_degrees))
    ## the matrix undoes the rotation, because it takes a point back to where it was on the original shape
    matrix = [[0.0, 0.0, 0.0] for _ in range(3)]
    axis_index = axis.value
    next_index = (axis_index + 1) % 3
    last_index = (axis_index + 2) % 3
    matrix[axis_index][axis_index] = 1.0
    matrix[next_index][next_index] = cos_angle
    matrix[next_index][last_index] = sin_angle
    matrix[last_index][next_index] = -sin_angle
    matrix[last_index][last_index] = cos_angle
    xx, xy, xz = matrix[0]
    yx, yy, yz = matrix[1]
    zx, zy, zz = matrix[2]

    @numba.njit(error_model="numpy")
    def rotated_fn(
        x: float,
        y: float,
        z: float,
    ) -> float:
        return shape_fn(
            xx * x + xy * y + xz * z,
            yx * x + yy * y + yz * z,
            zx * x + zy * y + zz * z,
        )

    return rotated_fn


## } MODULE
