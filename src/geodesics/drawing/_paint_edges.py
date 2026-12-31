## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numba
import numpy

## personal
from hlidskjalf import vector_operators
from hlidskjalf.scene_types import FloatArray
from hlidskjalf.vector_operators import Vector

## local
from geodesics.drawing import _estimate_distances
from geodesics.meshes.mesh_types import IndexArray, Mesh

##
## === GLOBAL PARAMS
##

## how much of the colour of the surface is left on an edge
EDGE_BRIGHTNESS: float = 0.3

##
## === LOOKUP TABLES
##


def create_edge_params(
    mesh: Mesh,
    *,
    line_width: float,
) -> tuple[Any, ...]:
    """
    Create what `compute_edge_color` needs besides the position.

    The triangles are sorted by the cell that they lie in, so that only those around a point have to be checked: cell number `n` holds the triangles from `cell_starts[n]` up to `cell_starts[n + 1]`. Everything is an array or a number, because `numba` cannot pass a tuple inside a tuple to a parallel loop.
    """
    lower_corner = numpy.asarray(mesh.bounds.lower_corner)
    cell_widths = numpy.asarray(mesh.cell_widths)
    centers = numpy.mean(mesh.vertices[mesh.triangles], axis=1)
    cell_indices = numpy.clip(
        numpy.floor((centers - lower_corner) / cell_widths).astype(numpy.int64),
        0,
        mesh.num_cells - 1,
    )
    cell_numbers = (cell_indices[:, 0] * mesh.num_cells +
                    cell_indices[:, 1]) * mesh.num_cells + cell_indices[:, 2]
    triangle_order = numpy.argsort(cell_numbers, kind="stable")
    cell_starts = numpy.searchsorted(
        cell_numbers[triangle_order],
        numpy.arange(mesh.num_cells**3 + 1),
    )
    return (
        mesh.vertices,
        mesh.triangles[triangle_order],
        cell_starts,
        mesh.num_cells,
        lower_corner,
        cell_widths,
        0.5 * line_width,
    )


##
## === EDGES
##


@numba.njit(error_model="numpy")
def _compute_cross(
    vector_a: Vector,
    vector_b: Vector,
) -> Vector:
    return (
        vector_a[1] * vector_b[2] - vector_a[2] * vector_b[1],
        vector_a[2] * vector_b[0] - vector_a[0] * vector_b[2],
        vector_a[0] * vector_b[1] - vector_a[1] * vector_b[0],
    )


@numba.njit(error_model="numpy")
def _measure_triangle(
    point: Vector,
    corners: tuple[Vector, Vector, Vector],
) -> tuple[float, float]:
    """
    Compute how far a point is from a triangle, and from its nearest edge after moving the point into the plane of the triangle.

    The curved surface bulges out from the flat triangles, so the edges are not on it. Moving the point into the plane first draws them where they would be seen from straight above.
    """
    normal = _compute_cross(
        vector_operators.add_scaled_vector(corners[1], corners[0], -1.0),
        vector_operators.add_scaled_vector(corners[2], corners[0], -1.0),
    )
    normal_length = numpy.sqrt(
        vector_operators.compute_dot_product(
            normal,
            normal,
        ),
    )
    ## a triangle without area has no plane, and its edges belong to its neighbours too
    if normal_length == 0.0:
        return numpy.inf, numpy.inf
    offset = vector_operators.add_scaled_vector(point, corners[0], -1.0)
    height = vector_operators.compute_dot_product(offset, normal) / normal_length
    plane_point = vector_operators.add_scaled_vector(point, normal, -height / normal_length)
    is_inside = True
    edge_distance = numpy.inf
    for corner_index in range(3):
        edge_start = corners[corner_index]
        edge_end = corners[(corner_index + 1) % 3]
        edge_distance = min(
            edge_distance,
            _estimate_distances.compute_segment_distance(plane_point, edge_start, edge_end),
        )
        inward_direction = _compute_cross(
            normal,
            vector_operators.add_scaled_vector(edge_end, edge_start, -1.0),
        )
        edge_offset = vector_operators.add_scaled_vector(plane_point, edge_start, -1.0)
        if vector_operators.compute_dot_product(edge_offset, inward_direction) < 0.0:
            is_inside = False
    if is_inside:
        return abs(height), edge_distance
    return numpy.sqrt(height**2 + edge_distance**2), edge_distance


@numba.njit(error_model="numpy")
def compute_edge_color(
    x: float,
    y: float,
    z: float,
    vertices: FloatArray,
    triangles: IndexArray,
    cell_starts: IndexArray,
    num_cells: int,
    lower_corner: FloatArray,
    cell_widths: FloatArray,
    half_line_width: float,
) -> Vector:
    """Darken the surface along the edges of the triangle closest to a point."""
    x_index = int((x - lower_corner[0]) / cell_widths[0])
    y_index = int((y - lower_corner[1]) / cell_widths[1])
    z_index = int((z - lower_corner[2]) / cell_widths[2])
    nearest_distance = numpy.inf
    edge_distance = numpy.inf
    ## the closest triangle can be in the cell next door
    for near_x_index in range(max(x_index - 1, 0), min(x_index + 2, num_cells)):
        for near_y_index in range(max(y_index - 1, 0), min(y_index + 2, num_cells)):
            for near_z_index in range(max(z_index - 1, 0), min(z_index + 2, num_cells)):
                cell_number = (near_x_index * num_cells + near_y_index) * num_cells + near_z_index
                for triangle_index in range(cell_starts[cell_number], cell_starts[cell_number + 1]):
                    index_a, index_b, index_c = triangles[triangle_index]
                    corners = (
                        (vertices[index_a, 0], vertices[index_a, 1], vertices[index_a, 2]),
                        (vertices[index_b, 0], vertices[index_b, 1], vertices[index_b, 2]),
                        (vertices[index_c, 0], vertices[index_c, 1], vertices[index_c, 2]),
                    )
                    triangle_distance, triangle_edge_distance = _measure_triangle((x, y, z), corners)
                    if triangle_distance < nearest_distance:
                        nearest_distance = triangle_distance
                        edge_distance = triangle_edge_distance
    if edge_distance < half_line_width:
        return (EDGE_BRIGHTNESS, EDGE_BRIGHTNESS, EDGE_BRIGHTNESS)
    return (1.0, 1.0, 1.0)


## } MODULE
