## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy

## local
from geodesics.meshes.mesh_types import Mesh

##
## === VERTICES
##


def find_nearest_vertex(
    mesh: Mesh,
    *,
    point: tuple[float, float, float],
) -> int:
    """Return the index of the vertex that is closest to a point, in a straight line."""
    squared_distances = numpy.sum((mesh.vertices - numpy.asarray(point))**2, axis=1)
    return int(numpy.argmin(squared_distances))


def find_neighbors(
    mesh: Mesh,
) -> list[list[int]]:
    """List the vertices that share an edge with each vertex."""
    neighbors: list[set[int]] = [set() for _ in range(mesh.vertices.shape[0])]
    for index_a, index_b, index_c in mesh.triangles.tolist():
        neighbors[index_a].update((index_b, index_c))
        neighbors[index_b].update((index_a, index_c))
        neighbors[index_c].update((index_a, index_b))
    ## sorted, so that ties between paths of the same length are always settled the same way
    return [sorted(_vertex_neighbors) for _vertex_neighbors in neighbors]


## } MODULE
