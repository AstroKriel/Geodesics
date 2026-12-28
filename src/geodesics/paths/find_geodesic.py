## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## personal
from hlidskjalf.scene_types import FloatArray

## local
from geodesics.meshes import find_vertices
from geodesics.meshes.mesh_types import Mesh
from geodesics.paths import find_shortest_path

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Geodesic:
    """
    The shortest path between two points on a surface.

    Fields
    ---
    - `points`:
        The vertices it goes through, from the start to the end; shape (num_points, 3).
    """

    points: FloatArray
    length: float


##
## === GEODESIC
##


def find_geodesic(
    mesh: Mesh,
    *,
    start_point: tuple[float, float, float],
    end_point: tuple[float, float, float],
) -> Geodesic:
    """
    Find the shortest path along the edges of a mesh, using A*.

    It starts and ends at the vertices closest to the two points, which do not have to be on the surface. Raises when the surface has separate pieces and the points are on different ones.
    """
    shortest_path = find_shortest_path.find_shortest_path(
        positions=mesh.vertices.tolist(),
        neighbors=find_vertices.find_neighbors(mesh),
        start_index=find_vertices.find_nearest_vertex(
            mesh,
            point=start_point,
        ),
        end_index=find_vertices.find_nearest_vertex(
            mesh,
            point=end_point,
        ),
    )
    if shortest_path is None:
        raise ValueError(
            f"`start_point` and `end_point` must be on the same piece of the surface; got {start_point} and {end_point}.",
        )
    return Geodesic(
        points=mesh.vertices[shortest_path.node_indices],
        length=shortest_path.length,
    )


## } MODULE
