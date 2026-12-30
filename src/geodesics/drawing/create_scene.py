## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

## personal
from hlidskjalf.backdrop import Backdrop
from hlidskjalf.scenes.surfaces.light_types import Lighting, LightSource
from hlidskjalf.scenes.surfaces.material_types import Material
from hlidskjalf.scenes.surfaces.surface_scene import SurfaceScene

## local
from geodesics.drawing import create_surfaces
from geodesics.meshes.mesh_types import Mesh
from geodesics.paths.find_geodesic import Geodesic
from geodesics.shapes.shape_types import ShapeFn

##
## === GLOBAL PARAMS
##

## these widths are fractions of the mean width of a cell
LINE_WIDTH: float = 0.08
PATH_RADIUS: float = 0.25
END_RADIUS: float = 0.6
SURFACE_MATERIAL: Material = Material(color=(0.95, 0.95, 0.96))
PATH_MATERIAL: Material = Material(color=(0.90, 0.27, 0.06))
START_MATERIAL: Material = Material(color=(0.12, 0.35, 0.95))
END_MATERIAL: Material = Material(color=(0.92, 0.16, 0.12))
## stricter than the default of `SurfaceScene`, which keeps sharp edges clean when the camera is far away
HIT_TOLERANCE: float = 1e-4
LIGHTING: Lighting = Lighting(ambient_brightness=0.6)
BACKDROP: Backdrop = Backdrop(
    zenith_color=(0.62, 0.74, 0.90),
    horizon_color=(0.97, 0.98, 1.00),
)

##
## === SCENE
##


def create_geodesic_scene(
    *,
    shape_fn: ShapeFn,
    mesh: Mesh,
    geodesic: Geodesic,
    light_azimuth: float = 0.0,
    light_elevation: float = 0.9,
) -> SurfaceScene:
    """
    Create a scene that shows a surface with the edges of its mesh, and a path across it; the start is blue, and the end is red.

    Parameters
    ---
    - `mesh`:
        Must be made from `shape_fn`.

    - `light_azimuth`, `light_elevation`:
        Where the light shines from, in radians; they mean the same as those of `OrbitalCamera`.
    """
    cell_width = sum(mesh.cell_widths) / 3.0
    mesh_surface = create_surfaces.create_mesh_surface(
        shape_fn,
        mesh=mesh,
        material=SURFACE_MATERIAL,
        line_width=LINE_WIDTH * cell_width,
    )
    path_surface = create_surfaces.create_path_surface(
        geodesic.points,
        radius=PATH_RADIUS * cell_width,
        material=PATH_MATERIAL,
    )
    end_surfaces = [
        create_surfaces.create_path_surface(
            _points,
            radius=END_RADIUS * cell_width,
            material=_material,
        ) for _points, _material in (
            (geodesic.points[:1], START_MATERIAL),
            (geodesic.points[-1:], END_MATERIAL),
        )
    ]
    return SurfaceScene(
        surfaces=[mesh_surface, path_surface, *end_surfaces],
        light_sources=[
            LightSource(
                azimuth=light_azimuth,
                elevation=light_elevation,
                distance=2.0 * math.dist(mesh.bounds.lower_corner, mesh.bounds.upper_corner),
                target=mesh_surface.bounding_ball.center,
            ),
        ],
        lighting=LIGHTING,
        backdrop=BACKDROP,
        hit_tolerance=HIT_TOLERANCE,
    )


## } MODULE
