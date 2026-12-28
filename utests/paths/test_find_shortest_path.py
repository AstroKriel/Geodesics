## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import math
import random
import unittest

## local
from geodesics.paths import find_shortest_path
from geodesics.paths.find_shortest_path import ShortestPath

##
## === HELPERS
##


def compute_lengths_by_relaxation(
    *,
    positions: list[tuple[float, float]],
    neighbors: list[list[int]],
    start_index: int,
) -> list[float]:
    """Compute the shortest length to every node by shortening paths until nothing changes; slow, but too simple to get wrong."""
    lengths = [math.inf] * len(positions)
    lengths[start_index] = 0.0
    has_changed = True
    while has_changed:
        has_changed = False
        for node_index, node_neighbors in enumerate(neighbors):
            for neighbor_index in node_neighbors:
                length = lengths[node_index] + math.dist(positions[node_index], positions[neighbor_index])
                if length < lengths[neighbor_index]:
                    lengths[neighbor_index] = length
                    has_changed = True
    return lengths


##
## === TEST SUITE
##


class TestFindShortestPath(unittest.TestCase):

    def test_detour_with_more_steps_can_be_shorter(
        self,
    ) -> None:
        shortest_path = find_shortest_path.find_shortest_path(
            positions=[(0.0, 0.0), (5.0, 5.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)],
            neighbors=[[1, 2], [0, 4], [0, 3], [2, 4], [1, 3]],
            start_index=0,
            end_index=4,
        )
        self.assertEqual(
            shortest_path,
            ShortestPath(
                node_indices=[0, 2, 3, 4],
                length=3.0,
            ),
        )

    def test_start_can_be_the_end(
        self,
    ) -> None:
        shortest_path = find_shortest_path.find_shortest_path(
            positions=[(0.0, 0.0), (1.0, 0.0)],
            neighbors=[[1], [0]],
            start_index=1,
            end_index=1,
        )
        self.assertEqual(
            shortest_path,
            ShortestPath(
                node_indices=[1],
                length=0.0,
            ),
        )

    def test_none_if_not_connected(
        self,
    ) -> None:
        shortest_path = find_shortest_path.find_shortest_path(
            positions=[(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)],
            neighbors=[[1], [0], []],
            start_index=0,
            end_index=2,
        )
        self.assertIsNone(shortest_path)

    def test_no_path_is_shorter_in_random_graphs(
        self,
    ) -> None:
        random_generator = random.Random(1)
        num_nodes = 60
        for _ in range(20):
            positions = [(random_generator.random(), random_generator.random()) for _ in range(num_nodes)]
            neighbor_sets: list[set[int]] = [set() for _ in range(num_nodes)]
            for _ in range(2 * num_nodes):
                index_a, index_b = random_generator.sample(range(num_nodes), 2)
                neighbor_sets[index_a].add(index_b)
                neighbor_sets[index_b].add(index_a)
            neighbors = [sorted(_neighbor_set) for _neighbor_set in neighbor_sets]
            lengths = compute_lengths_by_relaxation(
                positions=positions,
                neighbors=neighbors,
                start_index=0,
            )
            for end_index in range(num_nodes):
                shortest_path = find_shortest_path.find_shortest_path(
                    positions=positions,
                    neighbors=neighbors,
                    start_index=0,
                    end_index=end_index,
                )
                if shortest_path is None:
                    self.assertEqual(lengths[end_index], math.inf)
                else:
                    self.assertAlmostEqual(shortest_path.length, lengths[end_index])


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
