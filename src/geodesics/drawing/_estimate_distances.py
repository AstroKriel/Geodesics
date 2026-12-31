## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from collections.abc import Callable

## third-party
import numba
import numpy

## personal
from hlidskjalf.scene_types import Box, FloatArray
from hlidskjalf.vector_operators import Vector

## local
from geodesics.shapes.shape_types import ShapeFn

##
## === GLOBAL PARAMS
## the lengths are fractions of the diagonal of the bounds.
##

SLOPE_OFFSET: float = 1e-5
SHEET_THICKNESS: float = 1e-3
## a ray never moves further than this at once, since a distance judged from the slope is only right close to the surface
MAX_DISTANCE: float = 0.03
## the slope can change on the way to the surface, so rays only go part of the estimated distance
DISTANCE_FRACTION: float = 0.5

##
## === SHAPE
##


def create_sheet_distance_fn(
    shape_fn: ShapeFn,
    *,
    bounds: Box,
) -> Callable[..., float]:
    """
    Create a function that estimates the distance to the surface of a shape, as a thin sheet that ends at `bounds`.

    A shape only has to say which side of the surface a point is on, but rays need to know how far they can go. Close to the surface, that is the value of the shape divided by its slope. The sheet is what the mesh covers: a surface that leaves `bounds` is cut open there, and not closed off.
    """
    diagonal = math.dist(bounds.lower_corner, bounds.upper_corner)
    slope_offset = SLOPE_OFFSET * diagonal
    half_thickness = 0.5 * SHEET_THICKNESS * diagonal
    max_distance = MAX_DISTANCE * diagonal
    lower_x, lower_y, lower_z = bounds.lower_corner
    upper_x, upper_y, upper_z = bounds.upper_corner

    @numba.njit(error_model="numpy")
    def sheet_distance_fn(
        x: float,
        y: float,
        z: float,
    ) -> float:
        box_distance = max(lower_x - x, x - upper_x, lower_y - y, y - upper_y, lower_z - z, z - upper_z)
        difference_x = shape_fn(x + slope_offset, y, z) - shape_fn(x - slope_offset, y, z)
        difference_y = shape_fn(x, y + slope_offset, z) - shape_fn(x, y - slope_offset, z)
        difference_z = shape_fn(x, y, z + slope_offset) - shape_fn(x, y, z - slope_offset)
        slope = numpy.sqrt(difference_x**2 + difference_y**2 + difference_z**2) / (2.0 * slope_offset)
        value = abs(
            shape_fn(
                x,
                y,
                z,
            ),
        )
        ## written without a division, because the slope can be zero
        if DISTANCE_FRACTION * value >= max_distance * slope:
            surface_distance = max_distance
        else:
            surface_distance = DISTANCE_FRACTION * value / slope
        return max(surface_distance - half_thickness, box_distance)

    return sheet_distance_fn


##
## === PATH
##


@numba.njit(error_model="numpy")
def compute_segment_distance(
    point: Vector,
    segment_start: Vector,
    segment_end: Vector,
) -> float:
    """Compute the distance from a point to a straight line between two others; they may coincide."""
    offset_x, offset_y, offset_z = (
        point[0] - segment_start[0],
        point[1] - segment_start[1],
        point[2] - segment_start[2],
    )
    span_x, span_y, span_z = (
        segment_end[0] - segment_start[0],
        segment_end[1] - segment_start[1],
        segment_end[2] - segment_start[2],
    )
    squared_length = span_x**2 + span_y**2 + span_z**2
    fraction = 0.0
    if squared_length > 0.0:
        fraction = (offset_x * span_x + offset_y * span_y + offset_z * span_z) / squared_length
        fraction = min(max(fraction, 0.0), 1.0)
    return numpy.sqrt(
        (offset_x - fraction * span_x)**2 + (offset_y - fraction * span_y)**2 +
        (offset_z - fraction * span_z)**2,
    )


@numba.njit(error_model="numpy")
def compute_tube_distance(
    x: float,
    y: float,
    z: float,
    points: FloatArray,
    radius: float,
) -> float:
    """Compute the distance to a tube that joins the points with straight pieces; with one point, it is a ball."""
    last_index = points.shape[0] - 1
    nearest_distance = numpy.inf
    for point_index in range(max(
            last_index,
            1,
    ), ):
        next_index = min(point_index + 1, last_index)
        segment_distance = compute_segment_distance(
            (x, y, z),
            (points[point_index, 0], points[point_index, 1], points[point_index, 2]),
            (points[next_index, 0], points[next_index, 1], points[next_index, 2]),
        )
        nearest_distance = min(nearest_distance, segment_distance)
    return nearest_distance - radius


## } MODULE
