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
from geodesics.meshes import find_vertices
from geodesics.meshes.mesh_types import Mesh

##
## === GLOBAL PARAMS
##

## a square of two triangles, and a third triangle on its own
MESH: Mesh = Mesh(
    vertices=numpy.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [5.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [5.0, 1.0, 0.0],
        ],
    ),
    triangles=numpy.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]]),
    bounds=Box(
        lower_corner=(0.0, 0.0, 0.0),
        upper_corner=(10.0, 10.0, 10.0),
    ),
    num_cells=1,
)

##
## === TEST SUITE
##


class TestFindVertices(unittest.TestCase):

    def test_nearest_vertex(
        self,
    ) -> None:
        nearest_index = find_vertices.find_nearest_vertex(
            MESH,
            point=(0.9, 0.7, 2.0),
        )
        self.assertEqual(nearest_index, 2)

    def test_neighbors_share_an_edge(
        self,
    ) -> None:
        self.assertEqual(
            find_vertices.find_neighbors(MESH),
            [[1, 2, 3], [0, 2], [0, 1, 3], [0, 2], [5, 6], [4, 6], [4, 5]],
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
