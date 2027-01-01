## { SCRIPT
"""
Look at the shortest path between two points on a surface: explore it in a window, save a picture of it, or save an animation that goes around it.

Run it with `uv run demos/demo_geodesic.py`; `PROBLEM` chooses the surface, and `VIEW` what to do with it. When the window closes, the script prints the view it was left at. Paste that into the camera of the problem to save it as a snapshot or an orbit, next to this script. To make a picture in `gallery/`, choose the snapshot and set `SAVE_TO_GALLERY`.
"""

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

## personal
from hlidskjalf.scene_types import Box, OrbitalCamera
from hlidskjalf.views import (
    camera_info,
    choose_view,
    window_controls,
)
from hlidskjalf.views.choose_view import Views
from huginn import manage_log

## local
from geodesics.drawing import create_scene
from geodesics.meshes import create_mesh
from geodesics.paths import find_geodesic
from geodesics.shapes import create_shapes
from geodesics.shapes.shape_types import ShapeFn

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Problem:
    """A surface, two points to connect, and where to look from."""

    shape_fn: ShapeFn
    bounds: Box
    start_point: tuple[float, float, float]
    end_point: tuple[float, float, float]
    orbital_camera: OrbitalCamera


##
## === GLOBAL PARAMS
##

## a window to explore, one picture, or an animation; see `Views`
VIEW: Views = Views.INTERACTIVE
## write the view in the top left corner
SHOW_CAMERA_INFO: bool = False
## a larger, smoother version, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
NUM_PIXELS: int = 1000 if SAVE_TO_GALLERY else 500
NUM_PASSES: int = 8 if SAVE_TO_GALLERY else 2
## along each side of the bounds; more cells give smaller triangles
NUM_CELLS: int = 30
## the light comes from the left of the first view
LIGHT_ANGLE: float = -0.6


class Problems(Enum):
    ## a closed surface; the points are on opposite corners of one side
    GOURSAT_TANGLE = Problem(
        shape_fn=create_shapes.create_goursat_tangle(),
        bounds=Box(
            lower_corner=(-3.2, -3.2, -3.2),
            upper_corner=(3.2, 3.2, 3.2),
        ),
        start_point=(3.0, -3.0, -3.0),
        end_point=(-3.0, -3.0, 3.0),
        orbital_camera=OrbitalCamera(
            target=(0.0, 0.0, 0.0),
            distance=9.6,
            azimuth=-0.35,
            elevation=0.15,
            field_of_view=0.72,
            num_pixels_x=NUM_PIXELS,
            num_pixels_z=NUM_PIXELS,
        ),
    )
    ## a surface that goes on forever, cut off by the bounds
    GYROID = Problem(
        shape_fn=create_shapes.create_gyroid(wavenumber=0.6),
        bounds=Box(
            lower_corner=(-5.0, -5.0, -5.0),
            upper_corner=(5.0, 5.0, 5.0),
        ),
        start_point=(-5.0, 5.0, 5.0),
        end_point=(5.0, 5.0, -5.0),
        orbital_camera=OrbitalCamera(
            target=(0.0, 0.0, 0.0),
            distance=25.0,
            azimuth=2.3,
            elevation=0.6,
            field_of_view=0.72,
            num_pixels_x=NUM_PIXELS,
            num_pixels_z=NUM_PIXELS,
        ),
    )


PROBLEM: Problems = Problems.GOURSAT_TANGLE

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    problem = PROBLEM.value
    problem_name = PROBLEM.name.lower()
    surface_name = problem_name.replace("_", " ")
    scene_name = f"geodesic-surface={problem_name}"
    manage_log.log_task(f"finding geodesic: {surface_name}")
    mesh = create_mesh.create_mesh(
        problem.shape_fn,
        bounds=problem.bounds,
        num_cells=NUM_CELLS,
    )
    geodesic = find_geodesic.find_geodesic(
        mesh,
        start_point=problem.start_point,
        end_point=problem.end_point,
    )
    manage_log.log_outcome(
        f"found geodesic: {surface_name}",
        status=manage_log.OutcomeStatus.SUCCESS,
        items={
            "length": f"{geodesic.length:.3f}",
            "vertices": len(geodesic.points),
        },
    )
    if VIEW is Views.INTERACTIVE:
        manage_log.log_task("opening window: geodesic")
        manage_log.log_note("controls", items=window_controls.describe_controls())
        manage_log.log_note("window is black while the rendering code compiles")
    else:
        manage_log.log_task(f"rendering {VIEW.value}: geodesic")
    last_orbital_camera = choose_view.show_scene(
        create_scene.create_geodesic_scene(
            shape_fn=problem.shape_fn,
            mesh=mesh,
            geodesic=geodesic,
            light_azimuth=problem.orbital_camera.azimuth + LIGHT_ANGLE,
        ),
        orbital_camera=problem.orbital_camera,
        view=VIEW,
        output_dir=OUTPUT_DIR,
        scene_name=scene_name,
        num_passes=NUM_PASSES,
        show_camera_info=SHOW_CAMERA_INFO,
    )
    if VIEW is Views.INTERACTIVE:
        manage_log.log_outcome("window closed", status=manage_log.OutcomeStatus.SUCCESS)
        manage_log.log_note(
            "to save this view, change `VIEW` and paste these lines into the camera of the problem",
        )
        manage_log.log_return(camera_info.format_camera_lines(last_orbital_camera))
    else:
        manage_log.log_outcome(
            f"rendered {VIEW.value}: geodesic",
            status=manage_log.OutcomeStatus.SUCCESS,
            items={
                "file": choose_view.create_view_path(
                    view=VIEW,
                    output_dir=OUTPUT_DIR,
                    scene_name=scene_name,
                ),
            },
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
