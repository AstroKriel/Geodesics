## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numba
import numpy

## personal
from hlidskjalf.scene_types import Box

## local
from geodesics.meshes import create_mesh
from geodesics.paths import find_geodesic
from geodesics.shapes import create_shapes, shape_operators

##
## === HELPERS
##


@numba.njit
def tilted_plane_fn(
    x: float,
    _y: float,
    z: float,
) -> float:
    return z - 0.5 * x


##
## === TEST SUITE
##


class TestFindGeodesic(unittest.TestCase):

    def test_straight_line_on_a_plane(
        self,
    ) -> None:
        mesh = create_mesh.create_mesh(
            tilted_plane_fn,
            bounds=Box(
                lower_corner=(-1.0, -1.0, -1.0),
                upper_corner=(1.0, 1.0, 1.0),
            ),
            num_cells=9,
        )
        geodesic = find_geodesic.find_geodesic(
            mesh,
            start_point=(1.0, -1.0, 0.5),
            end_point=(1.0, 1.0, 0.5),
        )
        numpy.testing.assert_allclose(geodesic.points[0], (1.0, -1.0, 0.5), atol=1e-6)
        numpy.testing.assert_allclose(geodesic.points[-1], (1.0, 1.0, 0.5), atol=1e-6)
        self.assertAlmostEqual(geodesic.length, 2.0, places=6)

    def test_path_goes_over_a_mesh_with_corners_on_the_grid(
        self,
    ) -> None:
        ## the surface goes exactly through grid points, where marching cubes leaves triangles without area
        mesh = create_mesh.create_mesh(
            create_shapes.create_ball(radius=1.0),
            bounds=Box(
                lower_corner=(-1.5, -1.5, -1.5),
                upper_corner=(1.5, 1.5, 1.5),
            ),
            num_cells=12,
        )
        geodesic = find_geodesic.find_geodesic(
            mesh,
            start_point=(0.0, 0.0, 1.0),
            end_point=(0.0, 0.0, -1.0),
        )
        step_lengths = numpy.linalg.norm(numpy.diff(geodesic.points, axis=0), axis=1)
        self.assertAlmostEqual(geodesic.length, float(numpy.sum(step_lengths)))
        self.assertGreater(geodesic.length, 3.0)
        self.assertLess(geodesic.length, 3.8)

    def test_separate_pieces_are_not_connected(
        self,
    ) -> None:
        ball_fn = create_shapes.create_ball(radius=0.5)
        mesh = create_mesh.create_mesh(
            shape_operators.join_shapes(
                shape_operators.move_shape(
                    ball_fn,
                    offset=(-1.0, 0.0, 0.0),
                ),
                shape_operators.move_shape(
                    ball_fn,
                    offset=(1.0, 0.0, 0.0),
                ),
            ),
            bounds=Box(
                lower_corner=(-2.0, -2.0, -2.0),
                upper_corner=(2.0, 2.0, 2.0),
            ),
            num_cells=20,
        )
        with self.assertRaisesRegex(ValueError, "same piece"):
            find_geodesic.find_geodesic(
                mesh,
                start_point=(-1.5, 0.0, 0.0),
                end_point=(1.5, 0.0, 0.0),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
