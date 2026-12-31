## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## personal
from hlidskjalf.scene_types import Box

## local
from geodesics.meshes import create_mesh
from geodesics.shapes import create_shapes, shape_operators

##
## === TEST SUITE
##


class TestCreateMesh(unittest.TestCase):

    def test_vertices_are_on_the_surface(
        self,
    ) -> None:
        ## off-centre in a box with unequal sides, so that mixed-up axes or units would show
        center = (0.5, -1.0, 2.0)
        mesh = create_mesh.create_mesh(
            shape_operators.move_shape(
                create_shapes.create_ball(radius=0.4),
                offset=center,
            ),
            bounds=Box(
                lower_corner=(0.0, -2.0, 0.0),
                upper_corner=(1.0, 0.0, 3.0),
            ),
            num_cells=40,
        )
        radii = numpy.linalg.norm(mesh.vertices - numpy.asarray(center), axis=1)
        numpy.testing.assert_allclose(radii, 0.4, atol=2e-3)

    def test_cell_widths(
        self,
    ) -> None:
        mesh = create_mesh.create_mesh(
            create_shapes.create_ball(),
            bounds=Box(
                lower_corner=(-2.0, -2.0, -2.0),
                upper_corner=(2.0, 3.0, 4.0),
            ),
            num_cells=10,
        )
        numpy.testing.assert_allclose(mesh.cell_widths, (0.4, 0.5, 0.6))

    def test_surface_must_be_in_bounds(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`bounds`"):
            create_mesh.create_mesh(
                create_shapes.create_ball(),
                bounds=Box(
                    lower_corner=(2.0, 2.0, 2.0),
                    upper_corner=(3.0, 3.0, 3.0),
                ),
                num_cells=5,
            )

    def test_shape_must_be_compiled(
        self,
    ) -> None:
        with self.assertRaisesRegex(TypeError, "numba.njit"):
            create_mesh.create_mesh(
                lambda _x,
                _y,
                _z: _x,
                bounds=Box(
                    lower_corner=(-1.0, -1.0, -1.0),
                    upper_corner=(1.0, 1.0, 1.0),
                ),
                num_cells=5,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
