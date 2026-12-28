## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import math
import unittest

## third-party
import numpy

## personal
from hlidskjalf.scene_types import Box

## local
from geodesics.drawing import _estimate_distances
from geodesics.shapes import create_shapes

##
## === GLOBAL PARAMS
##

BOUNDS: Box = Box(
    lower_corner=(-2.0, -2.0, -2.0),
    upper_corner=(2.0, 2.0, 2.0),
)
DIAGONAL: float = math.sqrt(48.0)

##
## === TEST SUITE
##


class TestSheetDistance(unittest.TestCase):

    def test_never_more_than_the_distance(
        self,
    ) -> None:
        distance_fn = _estimate_distances.create_sheet_distance_fn(
            create_shapes.create_ball(radius=1.0),
            bounds=BOUNDS,
        )
        points = numpy.random.default_rng(0).uniform(-2.0, 2.0, size=(2000, 3))
        for point in points:
            self.assertLessEqual(distance_fn(*point), abs(float(numpy.linalg.norm(point)) - 1.0))

    def test_finds_the_surface_whatever_the_units_of_the_shape(
        self,
    ) -> None:
        distance_fn = _estimate_distances.create_sheet_distance_fn(
            create_shapes.create_gyroid(wavenumber=2.0),
            bounds=BOUNDS,
        )
        self.assertLess(distance_fn(0.0, 0.0, 0.0), 0.0)
        self.assertGreater(distance_fn(0.1, 0.1, 0.1), 0.0)

    def test_sheet_ends_at_the_bounds(
        self,
    ) -> None:
        distance_fn = _estimate_distances.create_sheet_distance_fn(
            create_shapes.create_tunnels(wavenumber=math.pi),
            bounds=BOUNDS,
        )
        ## both are on the surface, but the second is 0.5 outside the bounds
        self.assertLess(distance_fn(0.5, 0.5, 0.5), 0.0)
        self.assertAlmostEqual(distance_fn(2.5, 0.5, 0.5), 0.5)

    def test_finite_where_the_slope_is_zero(
        self,
    ) -> None:
        distance_fn = _estimate_distances.create_sheet_distance_fn(
            create_shapes.create_goursat_tangle(),
            bounds=BOUNDS,
        )
        self.assertLessEqual(distance_fn(0.0, 0.0, 0.0), _estimate_distances.MAX_DISTANCE * DIAGONAL)


class TestTubeDistance(unittest.TestCase):

    def test_beside_and_beyond_the_tube(
        self,
    ) -> None:
        points = numpy.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0]])
        for point, expected_distance in (
            ((1.0, 0.0, 1.0), 0.9),
            ((2.0, 1.0, 0.0), -0.1),
            ((-3.0, 4.0, 0.0), 4.9),
        ):
            distance = _estimate_distances.compute_tube_distance(*point, points, 0.1)
            self.assertAlmostEqual(distance, expected_distance)

    def test_one_point_is_a_ball(
        self,
    ) -> None:
        distance = _estimate_distances.compute_tube_distance(3.0, 4.0, 0.0, numpy.zeros((1, 3)), 1.0)
        self.assertAlmostEqual(distance, 4.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
