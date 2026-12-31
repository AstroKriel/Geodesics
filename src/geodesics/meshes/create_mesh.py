## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numba
import numpy

from skimage import measure

## personal
from hlidskjalf.scene_types import Box, FloatArray

## local
from geodesics.meshes.mesh_types import Mesh
from geodesics.shapes import shape_types
from geodesics.shapes.shape_types import ShapeFn

##
## === SAMPLING
##


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _sample_shape(
    shape_fn: ShapeFn,
    x_positions: FloatArray,
    y_positions: FloatArray,
    z_positions: FloatArray,
) -> FloatArray:
    """Evaluate the shape at every point of a grid; the axes of the result are x, y, z."""
    values = numpy.empty((x_positions.shape[0], y_positions.shape[0], z_positions.shape[0]))
    for x_index in numba.prange(x_positions.shape[0]):
        for y_index in range(y_positions.shape[0]):
            for z_index in range(z_positions.shape[0]):
                values[x_index, y_index, z_index] = shape_fn(
                    x_positions[x_index],
                    y_positions[y_index],
                    z_positions[z_index],
                )
    return values


def _ensure_surface_is_in_bounds(
    *,
    values: FloatArray,
    bounds: Box,
) -> None:
    values_are_finite = bool(numpy.all(numpy.isfinite(values)))
    if not values_are_finite:
        raise ValueError("`shape_fn` must be finite everywhere in `bounds`.")
    surface_is_in_bounds = float(numpy.min(values)) < 0.0 < float(numpy.max(values))
    if not surface_is_in_bounds:
        raise ValueError(
            f"`bounds` must hold part of the surface, where `shape_fn` changes sign; got {bounds}. If the surface is"
            " in there, raise `num_cells`.",
        )


##
## === MESH
##


def create_mesh(
    shape_fn: ShapeFn,
    *,
    bounds: Box,
    num_cells: int,
) -> Mesh:
    """Cover the surface of a shape with triangles, using marching cubes with `num_cells` cells along each side of `bounds`."""
    shape_types.ensure_shape_fn_is_compiled(shape_fn)
    if not num_cells >= 1:
        raise ValueError(f"`num_cells` must be at least 1; got {num_cells}.")
    x_positions, y_positions, z_positions = (
        numpy.linspace(_lower_bound, _upper_bound, num_cells + 1)
        for _lower_bound, _upper_bound in zip(bounds.lower_corner, bounds.upper_corner, strict=True)
    )
    values = _sample_shape(shape_fn, x_positions, y_positions, z_positions)
    _ensure_surface_is_in_bounds(
        values=values,
        bounds=bounds,
    )
    grid_vertices, triangles, _, _ = measure.marching_cubes(
        values,
        level=0.0,
    )
    ## marching cubes measures in cells, starting from the lower corner
    box_widths = numpy.subtract(bounds.upper_corner, bounds.lower_corner)
    vertices = numpy.asarray(
        bounds.lower_corner,
    ) + grid_vertices.astype(numpy.float64) * box_widths / num_cells
    return Mesh(
        vertices=vertices,
        triangles=triangles.astype(numpy.int64),
        bounds=bounds,
        num_cells=num_cells,
    )


## } MODULE
