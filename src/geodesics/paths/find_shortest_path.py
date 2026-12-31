## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import heapq
import math

from collections.abc import Sequence
from dataclasses import dataclass

##
## === DATA TYPES
##


@dataclass(frozen=True)
class ShortestPath:
    """
    A path through a graph.

    Fields
    ---
    - `node_indices`:
        The nodes it goes through, from the start to the end; both are included.

    - `length`:
        The straight-line lengths of its steps, added up.
    """

    node_indices: list[int]
    length: float


##
## === SEARCH
##


def _trace_back(
    *,
    previous_indices: dict[int, int],
    end_index: int,
) -> list[int]:
    """Follow each node back to the one before it, until the start, which has none."""
    node_indices = [end_index]
    while node_indices[-1] in previous_indices:
        node_indices.append(previous_indices[node_indices[-1]])
    node_indices.reverse()
    return node_indices


def find_shortest_path(
    *,
    positions: Sequence[Sequence[float]],
    neighbors: Sequence[Sequence[int]],
    start_index: int,
    end_index: int,
) -> ShortestPath | None:
    """
    Find the shortest path between two nodes of a graph with A*; `None` if they are not connected.

    Of the nodes it has reached, A* always continues from the one where the path so far plus the straight line to the end is shortest. A path can never be shorter than that line, so the first path to arrive is the shortest.

    Parameters
    ---
    - `positions`:
        Where each node is, in any number of dimensions.

    - `neighbors`:
        The indices of the nodes that can be reached from each node in one step.
    """
    end_position = positions[end_index]
    lengths_so_far = {start_index: 0.0}
    previous_indices: dict[int, int] = {}
    finished_indices: set[int] = set()
    ## each entry is (estimated length of the whole path, node index)
    queue = [(math.dist(positions[start_index], end_position), start_index)]
    while queue:
        _, node_index = heapq.heappop(queue)
        ## a node is queued again whenever a shorter way to it is found; only the first to come out counts
        if node_index in finished_indices:
            continue
        if node_index == end_index:
            return ShortestPath(
                node_indices=_trace_back(
                    previous_indices=previous_indices,
                    end_index=end_index,
                ),
                length=lengths_so_far[end_index],
            )
        finished_indices.add(node_index)
        for neighbor_index in neighbors[node_index]:
            if neighbor_index in finished_indices:
                continue
            length_so_far = lengths_so_far[node_index] + math.dist(
                positions[node_index],
                positions[neighbor_index],
            )
            if length_so_far < lengths_so_far.get(neighbor_index, math.inf):
                lengths_so_far[neighbor_index] = length_so_far
                previous_indices[neighbor_index] = node_index
                remaining_length = math.dist(positions[neighbor_index], end_position)
                heapq.heappush(queue, (length_so_far + remaining_length, neighbor_index))
    return None


## } MODULE
