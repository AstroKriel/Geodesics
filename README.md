# Geodesics

The shortest path between two points on a curved surface is called a geodesic, and only simple surfaces, such as a sphere, have a formula for it. This project finds the path for any surface that you can write as a function `f(x, y, z) = 0`: it covers the surface with a mesh of triangles, using marching cubes, and then searches for the shortest way along the edges with A*. The function has to be known exactly, so a surface that is only given as a set of points is out of scope.

---

## Getting set up

Clone the repository and install it with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/AstroKriel/Geodesics.git
cd Geodesics
uv sync
```

---

## Quick start

### Exploring an example

```bash
uv run demos/demo_geodesic.py
```

This finds a path across Goursat's tangle, and opens it in a window. Drag to rotate, drag with the right button to pan, scroll to zoom, and press escape to stop. To save a picture instead, change `VIEW` in the script; `PROBLEM` switches to a gyroid.

### Using your own surface

Write a function that is zero on the surface, negative on one side and positive on the other, and compile it with `numba`. This is a torus:

```python
from pathlib import Path

import numba
import numpy
from geodesics.drawing import create_scene
from geodesics.meshes import create_mesh
from geodesics.paths import find_geodesic
from hlidskjalf.scene_types import Box, OrbitCamera
from hlidskjalf.views import render_pictures


@numba.njit
def torus_fn(x, y, z):
    return (numpy.sqrt(x**2 + y**2) - 1.0)**2 + z**2 - 0.4**2


mesh = create_mesh.create_mesh(
    torus_fn,
    bounds=Box(
        lower_corner=(-1.5, -1.5, -1.5),
        upper_corner=(1.5, 1.5, 1.5),
    ),
    num_cells=30,
)
geodesic = find_geodesic.find_geodesic(
    mesh,
    start_point=(-1.4, -0.3, 0.0),
    end_point=(1.0, -0.3, 0.4),
)
print(geodesic.length, geodesic.points)
```

The path starts and ends at the vertices closest to the two points. More cells give smaller triangles, and take longer. To draw the result, with the edges of the mesh on the surface:

```python
geodesic_scene = create_scene.create_geodesic_scene(
    shape_fn=torus_fn,
    mesh=mesh,
    geodesic=geodesic,
)
picture = render_pictures.render_picture(
    geodesic_scene,
    camera=OrbitCamera(
        target=(0.0, 0.0, 0.0),
        distance=5.0,
        azimuth=0.0,
        elevation=0.7,
        field_of_view=0.7,
        num_pixels_x=600,
        num_pixels_z=600,
    ),
)
render_pictures.save_picture(
    picture,
    file_path=Path("torus.png"),
)
```

### Combining shapes

`create_shapes` has a ball, a box, Goursat's tangle, a gyroid, a lattice of tunnels, and the Mandelbulb. `shape_operators` joins, intersects, cuts, moves and rotates them, or shapes of your own, and what comes out is a surface like any other:

```python
from geodesics.shapes import create_shapes, shape_operators

box_without_ball_fn = shape_operators.cut_shape(
    create_shapes.create_box(half_width=1.0),
    cutter_fn=create_shapes.create_ball(radius=1.25),
)
```

`demos/demo_shape_operations.py` shows five combinations.

### Searching something other than a surface

`find_shortest_path` only needs to know where places are, and which are next to each other. `demos/demo_maze.py` uses it to solve a maze.

---

## Running the test suite

```bash
uv run pytest
```

Run the validation tests, which compare paths on a ball with great circles, and save a figure to `figures/`:

```bash
uv run vtests/run_all.py
```

---

## Project layout

```text
Geodesics/
├── src/geodesics/
│   ├── shapes/  # functions that define surfaces, and ways to combine them
│   ├── meshes/  # covers a surface with triangles
│   ├── paths/  # A*, and geodesics on a mesh
│   └── drawing/  # turns a mesh and a path into a scene for hlidskjalf
├── demos/  # scripts that show what the project does
├── utests/  # unit tests
└── vtests/  # validation tests
```

---

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
