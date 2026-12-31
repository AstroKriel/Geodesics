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
from geodesics.drawing import create_scene
from geodesics.meshes import create_mesh
from geodesics.paths import find_geodesic
from geodesics.shapes import create_shapes

##
## === TEST SUITE
##


class TestCreateScene(unittest.TestCase):

    def test_what_each_ray_sees(
        self,
    ) -> None:
        ball_fn = create_shapes.create_ball(radius=1.0)
        mesh = create_mesh.create_mesh(
            ball_fn,
            bounds=Box(
                lower_corner=(-1.2, -1.2, -1.2),
                upper_corner=(1.2, 1.2, 1.2),
            ),
            num_cells=12,
        )
        geodesic = find_geodesic.find_geodesic(
            mesh,
            start_point=(-0.7, -0.7, 0.0),
            end_point=(0.7, -0.7, 0.0),
        )
        scene = create_scene.create_geodesic_scene(
            shape_fn=ball_fn,
            mesh=mesh,
            geodesic=geodesic,
        )
        ray_targets = numpy.array(
            [
                geodesic.points[0],
                geodesic.points[-1],
                geodesic.points[len(geodesic.points) // 2],
                [0.0, -0.6, 0.8],  # only the surface
                [0.0, 0.0, 3.0],  # only the backdrop
            ],
        )
        ray_origin = numpy.array([0.0, -6.0, 0.0])
        ray_directions = ray_targets - ray_origin
        ray_directions /= numpy.linalg.norm(
            ray_directions,
            axis=1,
            keepdims=True,
        )
        start_color, end_color, path_color, surface_color, backdrop_color = scene.compute_ray_colors(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
        )
        self.assertEqual(int(numpy.argmax(start_color)), 2)
        self.assertGreater(end_color[0], 3.0 * end_color[1])
        self.assertGreater(path_color[0], 2.0 * path_color[1])
        self.assertLess(float(numpy.ptp(surface_color)), 0.05)
        numpy.testing.assert_allclose(backdrop_color, scene.backdrop.compute_colors(ray_directions[-1:])[0])


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
