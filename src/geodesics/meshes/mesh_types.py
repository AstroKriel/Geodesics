## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import TypeAlias

## third-party
import numpy

from numpy.typing import NDArray

## personal
from hlidskjalf.scene_types import Box, FloatArray

##
## === TYPE ALIASES
##

IndexArray: TypeAlias = NDArray[numpy.int64]

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Mesh:
    """
    A surface made of triangles.

    Fields
    ---
    - `vertices`:
        The corners of the triangles, in the coordinates of the shape; shape (num_vertices, 3).

    - `triangles`:
        The indices of the three vertices of each triangle; shape (num_triangles, 3).

    - `bounds`:
        The box in which the surface was sampled; a surface that leaves it has an open edge there.

    - `num_cells`:
        The number of sampling cells along each side of `bounds`; each triangle lies within one cell.
    """

    vertices: FloatArray
    triangles: IndexArray
    bounds: Box
    num_cells: int

    @property
    def cell_widths(
        self,
    ) -> tuple[float, float, float]:
        lower_x, lower_y, lower_z = self.bounds.lower_corner
        upper_x, upper_y, upper_z = self.bounds.upper_corner
        return (
            (upper_x - lower_x) / self.num_cells,
            (upper_y - lower_y) / self.num_cells,
            (upper_z - lower_z) / self.num_cells,
        )


## } MODULE
