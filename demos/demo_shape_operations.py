## { SCRIPT
"""
Look at a box and a ball, and at what comes from combining them: a box with a ball cut out, a turned box on a ball, and the part of a box that lies inside two balls.

Run it with `uv run demos/demo_shape_operations.py`; `VIEW` chooses between a window to explore, a picture, and an animation. To make the picture in `gallery/`, choose the snapshot and set `SAVE_TO_GALLERY`.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## personal
from hlidskjalf.scene_types import Box, OrbitalCamera
from hlidskjalf.scenes.surfaces.light_types import LightSource
from hlidskjalf.scenes.surfaces.surface_scene import SurfaceScene
from hlidskjalf.scenes.surfaces.surface_types import Surface
from hlidskjalf.views import choose_view, window_controls
from hlidskjalf.views.choose_view import Views
from huginn import manage_log

## local
from geodesics.drawing import create_scene, create_surfaces
from geodesics.shapes import create_shapes, shape_operators
from geodesics.shapes.shape_operators import Axes
from geodesics.shapes.shape_types import ShapeFn

##
## === GLOBAL PARAMS
##

## a window to explore, one picture, or an animation; see `Views`
VIEW: Views = Views.INTERACTIVE
## a larger, smoother version, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
NUM_PIXELS_X: int = 1500 if SAVE_TO_GALLERY else 750
NUM_PASSES: int = 8 if SAVE_TO_GALLERY else 2
SHAPE_SPACING: float = 3.6
ORBITAL_CAMERA: OrbitalCamera = OrbitalCamera(
    target=(0.0, 0.0, 0.8),
    distance=30.0,
    azimuth=0.15,
    elevation=0.35,
    field_of_view=0.23,
    num_pixels_x=NUM_PIXELS_X,
    num_pixels_z=3 * NUM_PIXELS_X // 10,
)

##
## === SHAPES
##


def create_combined_shapes() -> list[ShapeFn]:
    """Create the five shapes, each around the origin."""
    box = create_shapes.create_box(half_width=1.0)
    ball = create_shapes.create_ball(radius=1.0)
    box_without_ball = shape_operators.cut_shape(box, cutter_fn=create_shapes.create_ball(radius=1.25))
    turned_box = shape_operators.rotate_shape(
        shape_operators.rotate_shape(
            box,
            axis=Axes.Z,
            angle_degrees=45.0,
        ),
        axis=Axes.X,
        angle_degrees=45.0,
    )
    box_on_ball = shape_operators.join_shapes(
        ball,
        shape_operators.move_shape(turned_box, offset=(0.0, 0.0, 2.0)),
    )
    two_balls = shape_operators.join_shapes(
        shape_operators.move_shape(ball, offset=(-0.8, 0.0, 0.0)),
        shape_operators.move_shape(ball, offset=(0.8, 0.0, 0.0)),
    )
    box_inside_balls = shape_operators.intersect_shapes(box, two_balls)
    return [box, ball, box_without_ball, box_on_ball, box_inside_balls]


def create_row_scene() -> SurfaceScene:
    """Put the shapes in a row along the x axis."""
    shape_fns = create_combined_shapes()
    surfaces: list[Surface] = []
    for shape_index, shape_fn in enumerate(shape_fns):
        offset_x = SHAPE_SPACING * (shape_index - 0.5 * (len(shape_fns) - 1))
        surfaces.append(
            create_surfaces.create_shape_surface(
                shape_operators.move_shape(shape_fn, offset=(offset_x, 0.0, 0.0)),
                bounds=Box(
                    lower_corner=(offset_x - 1.8, -1.8, -1.2),
                    upper_corner=(offset_x + 1.8, 1.8, 3.8),
                ),
                material=create_scene.SURFACE_MATERIAL,
            ),
        )
    return SurfaceScene(
        surfaces=surfaces,
        light_sources=[
            LightSource(
                azimuth=-0.4,
                elevation=0.8,
                distance=40.0,
            ),
        ],
        lighting=create_scene.LIGHTING,
        backdrop=create_scene.BACKDROP,
        hit_tolerance=create_scene.HIT_TOLERANCE,
    )


##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    if VIEW is Views.INTERACTIVE:
        manage_log.log_task("opening window: combined shapes")
        manage_log.log_note("controls", items=window_controls.describe_controls())
        manage_log.log_note("window is black while the rendering code compiles")
    else:
        manage_log.log_task(f"rendering {VIEW.value}: combined shapes")
    choose_view.show_scene(
        create_row_scene(),
        orbital_camera=ORBITAL_CAMERA,
        view=VIEW,
        output_dir=OUTPUT_DIR,
        scene_name="shape_operations",
        num_passes=NUM_PASSES,
    )
    if VIEW is Views.INTERACTIVE:
        manage_log.log_outcome("window closed", status=manage_log.OutcomeStatus.SUCCESS)
    else:
        manage_log.log_outcome(
            f"rendered {VIEW.value}: combined shapes",
            status=manage_log.OutcomeStatus.SUCCESS,
            items={
                "file":
                choose_view.create_view_path(
                    view=VIEW,
                    output_dir=OUTPUT_DIR,
                    scene_name="shape_operations",
                ),
            },
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
