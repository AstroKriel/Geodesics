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
from geodesics.drawing import _paint_edges
from geodesics.meshes import create_mesh
from geodesics.shapes import create_shapes

##
## === TEST SUITE
##


class TestPaintEdges(unittest.TestCase):

    def setUp(
        self,
    ) -> None:
        self.mesh = create_mesh.create_mesh(
            create_shapes.create_ball(radius=1.0),
            bounds=Box(
                lower_corner=(-1.3, -1.3, -1.3),
                upper_corner=(1.3, 1.3, 1.3),
            ),
            num_cells=11,
        )
        self.edge_params = _paint_edges.create_edge_params(
            self.mesh,
            line_width=0.01,
        )

    def _compute_brightnesses(
        self,
        points: numpy.ndarray,
    ) -> list[float]:
        """Compute the brightness at points on the flat triangles, after moving them out to the ball."""
        surface_points = points / numpy.linalg.norm(
            points,
            axis=1,
            keepdims=True,
        )
        return [_paint_edges.compute_edge_color(*_point, *self.edge_params)[0] for _point in surface_points]

    def test_middles_of_edges_are_dark(
        self,
    ) -> None:
        corners = self.mesh.vertices[self.mesh.triangles]
        brightnesses = self._compute_brightnesses(0.5 * (corners[:, 0] + corners[:, 1]))
        self.assertGreater(numpy.mean(numpy.asarray(brightnesses) < 1.0), 0.95)

    def test_middles_of_large_triangles_are_bright(
        self,
    ) -> None:
        corners = self.mesh.vertices[self.mesh.triangles]
        areas = 0.5 * numpy.linalg.norm(
            numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
            axis=1,
        )
        is_large = areas > numpy.median(areas)
        brightnesses = self._compute_brightnesses(
            numpy.mean(
                corners[is_large],
                axis=1,
            ),
        )
        self.assertTrue(all(_brightness == 1.0 for _brightness in brightnesses))


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
