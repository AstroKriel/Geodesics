## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from geodesics.shapes import create_shapes, shape_operators
from geodesics.shapes.shape_operators import Axes

##
## === TEST SUITE
##


class TestShapeOperators_Combining(unittest.TestCase):

    def setUp(
        self,
    ) -> None:
        self.box_fn = create_shapes.create_box(half_width=1.0)
        self.ball_fn = create_shapes.create_ball(radius=1.25)

    def test_which_points_are_kept(
        self,
    ) -> None:
        only_in_box = (0.95, 0.95, 0.0)
        only_in_ball = (1.1, 0.0, 0.0)
        in_both = (0.0, 0.0, 0.0)
        for operation_name, shape_fn, kept_points, removed_points in (
            (
                "join",
                shape_operators.join_shapes(self.box_fn, self.ball_fn),
                (only_in_box, only_in_ball, in_both),
                (),
            ),
            (
                "intersect",
                shape_operators.intersect_shapes(self.box_fn, self.ball_fn),
                (in_both, ),
                (only_in_box, only_in_ball),
            ),
            (
                "cut",
                shape_operators.cut_shape(
                    self.box_fn,
                    cutter_fn=self.ball_fn,
                ),
                (only_in_box, ),
                (only_in_ball, in_both),
            ),
        ):
            with self.subTest(operation_name):
                for point in kept_points:
                    self.assertLess(shape_fn(*point), 0.0)
                for point in removed_points:
                    self.assertGreater(shape_fn(*point), 0.0)


class TestShapeOperators_Placing(unittest.TestCase):

    def setUp(
        self,
    ) -> None:
        ## a small ball away from the origin, so that mirroring or turning the wrong way moves it somewhere else
        self.marker_fn = shape_operators.move_shape(
            create_shapes.create_ball(radius=0.1),
            offset=(1.0, 2.0, 3.0),
        )

    def test_move(
        self,
    ) -> None:
        self.assertLess(self.marker_fn(1.0, 2.0, 3.0), 0.0)

    def test_moving_twice_adds_up_without_mirroring(
        self,
    ) -> None:
        moved_fn = shape_operators.move_shape(
            self.marker_fn,
            offset=(5.0, 0.0, -1.0),
        )
        self.assertLess(moved_fn(6.0, 2.0, 2.0), 0.0)

    def test_quarter_turn_is_anticlockwise(
        self,
    ) -> None:
        for axis, turned_center in (
            (Axes.X, (1.0, -3.0, 2.0)),
            (Axes.Y, (3.0, 2.0, -1.0)),
            (Axes.Z, (-2.0, 1.0, 3.0)),
        ):
            with self.subTest(axis.name):
                rotated_fn = shape_operators.rotate_shape(
                    self.marker_fn,
                    axis=axis,
                    angle_degrees=90.0,
                )
                self.assertLess(rotated_fn(*turned_center), 0.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
