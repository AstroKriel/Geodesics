## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

## third-party
import numpy

## personal
from hlidskjalf.scene_types import (
    Ball,
    Box,
    FloatArray,
)
from hlidskjalf.scenes.surfaces.material_types import Material
from hlidskjalf.scenes.surfaces.surface_types import Surface

## local
from geodesics.drawing import _estimate_distances, _paint_edges
from geodesics.meshes.mesh_types import Mesh
from geodesics.shapes import shape_types
from geodesics.shapes.shape_types import ShapeFn

##
## === SHAPES
##


def _create_ball_around_box(
    box: Box,
) -> Ball:
    center_x, center_y, center_z = (
        0.5 * (_lower_bound + _upper_bound)
        for _lower_bound, _upper_bound in zip(box.lower_corner, box.upper_corner, strict=True)
    )
    return Ball(
        center=(center_x, center_y, center_z),
        ## slightly larger, so that the corners are not cut off
        radius=0.505 * math.dist(box.lower_corner, box.upper_corner),
    )


def create_shape_surface(
    shape_fn: ShapeFn,
    *,
    bounds: Box,
    material: Material,
) -> Surface:
    """Create the part of a surface that lies in `bounds`, to be drawn by `hlidskjalf`."""
    shape_types.ensure_shape_fn_is_compiled(shape_fn)
    return Surface(
        signed_distance_fn=_estimate_distances.create_sheet_distance_fn(
            shape_fn,
            bounds=bounds,
        ),
        bounding_ball=_create_ball_around_box(bounds),
        material=material,
    )


def create_mesh_surface(
    shape_fn: ShapeFn,
    *,
    mesh: Mesh,
    material: Material,
    line_width: float,
) -> Surface:
    """Create the part of a surface that a mesh covers, with the edges of the mesh drawn on it; `mesh` must be made from `shape_fn`."""
    shape_types.ensure_shape_fn_is_compiled(shape_fn)
    return Surface(
        signed_distance_fn=_estimate_distances.create_sheet_distance_fn(
            shape_fn,
            bounds=mesh.bounds,
        ),
        bounding_ball=_create_ball_around_box(mesh.bounds),
        material=material,
        color_fn=_paint_edges.compute_edge_color,
        color_params=_paint_edges.create_edge_params(
            mesh,
            line_width=line_width,
        ),
    )


##
## === PATHS
##


def create_path_surface(
    points: FloatArray,
    *,
    radius: float,
    material: Material,
) -> Surface:
    """Create a tube that joins the points with straight pieces, or a ball when there is only one; `points` has shape (num_points, 3)."""
    center = 0.5 * (numpy.min(points, axis=0) + numpy.max(points, axis=0))
    furthest_distance = float(
        numpy.max(
            numpy.linalg.norm(
                points - center,
                axis=1,
            ),
        ),
    )
    center_x, center_y, center_z = center.tolist()
    return Surface(
        signed_distance_fn=_estimate_distances.compute_tube_distance,
        signed_distance_params=(points, radius),
        bounding_ball=Ball(
            center=(center_x, center_y, center_z),
            radius=1.01 * (furthest_distance + radius),
        ),
        material=material,
    )


## } MODULE
