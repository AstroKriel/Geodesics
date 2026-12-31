## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import math
import unittest

## local
from geodesics.shapes import create_shapes

##
## === TEST SUITE
##


class TestCreateShapes(unittest.TestCase):

    def test_closed_shapes_are_negative_inside(
        self,
    ) -> None:
        for shape_name, shape_fn, inside_point in (
            ("ball", create_shapes.create_ball(), (0.0, 0.0, 0.0)),
            ("box", create_shapes.create_box(), (0.9, 0.9, 0.9)),
            ("goursat tangle", create_shapes.create_goursat_tangle(), (1.5, 1.5, 1.5)),
            ("mandelbulb", create_shapes.create_mandelbulb(), (0.0, 0.0, 0.0)),
        ):
            with self.subTest(shape_name):
                self.assertLess(shape_fn(*inside_point), 0.0)
                self.assertGreater(shape_fn(4.0, 4.0, 4.0), 0.0)

    def test_ball_gives_the_distance(
        self,
    ) -> None:
        ball_fn = create_shapes.create_ball(radius=2.0)
        self.assertAlmostEqual(ball_fn(3.0, 4.0, 0.0), 3.0)

    def test_box_has_flat_sides(
        self,
    ) -> None:
        box_fn = create_shapes.create_box(half_width=2.0)
        for point in ((2.0, 0.3, -1.0), (0.3, -2.0, 1.0), (1.0, -1.9, 2.0)):
            self.assertAlmostEqual(box_fn(*point), 0.0)

    def test_repeating_shapes_have_the_right_period(
        self,
    ) -> None:
        period = 2.0 * math.pi / 0.5
        for shape_fn in (
                create_shapes.create_gyroid(wavenumber=0.5),
                create_shapes.create_tunnels(wavenumber=0.5),
        ):
            self.assertAlmostEqual(shape_fn(0.3, 1.1, 2.0), shape_fn(0.3 + period, 1.1 - period, 2.0))
            self.assertNotAlmostEqual(shape_fn(0.3, 1.1, 2.0), shape_fn(0.3 + 0.5 * period, 1.1, 2.0))

    def test_poles_of_the_mandelbulb_are_along_z(
        self,
    ) -> None:
        mandelbulb_fn = create_shapes.create_mandelbulb()
        ## a Mandelbulb of power n looks the same after each turn of 1 / (n - 1) around its poles
        turned_value = mandelbulb_fn(
            1.3 * math.cos(2.0 * math.pi / 7.0),
            1.3 * math.sin(2.0 * math.pi / 7.0),
            0.2,
        )
        self.assertAlmostEqual(mandelbulb_fn(1.3, 0.0, 0.2), turned_value)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
