## { SCRIPT
"""
Solve a maze with the same search that finds paths across surfaces; all it needs is where the open cells are, and which are next to each other.

Run it with `uv run demos/demo_maze.py`; the picture is saved next to it. To make the one in `gallery/`, set `SAVE_TO_GALLERY` first.
"""

##
## === DEPENDENCIES
##

## stdlib
import random
from pathlib import Path

## third-party
import matplotlib.pyplot as mpl_plot
import numpy
from numpy.typing import NDArray

## personal
from huginn import manage_log

## local
from geodesics.paths import find_shortest_path

##
## === GLOBAL PARAMS
##

SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
DOTS_PER_INCH: int = 200 if SAVE_TO_GALLERY else 100
## rooms are separated by walls that are as thick as a room
NUM_ROOMS_X: int = 16
NUM_ROOMS_Y: int = 10
## the same seed always gives the same maze
SEED: int = 4
STEPS: tuple[tuple[int, int], ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))

##
## === MAZE
##


def generate_maze() -> NDArray[numpy.bool_]:
    """
    Generate a maze by walking to a random new room until stuck, then going back to the last room with a way on; `True` where a cell is open.

    Every room can be reached, and in only one way.
    """
    random_generator = random.Random(SEED)
    is_open = numpy.zeros((2 * NUM_ROOMS_X + 1, 2 * NUM_ROOMS_Y + 1), dtype=numpy.bool_)
    is_open[1, 1] = True
    visited_rooms = [(0, 0)]
    while visited_rooms:
        room_x, room_y = visited_rooms[-1]
        open_steps = [
            (_step_x, _step_y) for _step_x, _step_y in STEPS
            if 0 <= room_x + _step_x < NUM_ROOMS_X and 0 <= room_y + _step_y < NUM_ROOMS_Y
            and not is_open[2 * (room_x + _step_x) + 1, 2 * (room_y + _step_y) + 1]
        ]
        if not open_steps:
            visited_rooms.pop()
            continue
        step_x, step_y = random_generator.choice(open_steps)
        ## open the wall in between, then the new room
        is_open[2 * room_x + 1 + step_x, 2 * room_y + 1 + step_y] = True
        is_open[2 * (room_x + step_x) + 1, 2 * (room_y + step_y) + 1] = True
        visited_rooms.append((room_x + step_x, room_y + step_y))
    return is_open


def find_open_neighbors(
    open_cells: list[tuple[int, int]],
) -> list[list[int]]:
    """List the open cells next to each open cell, by their index."""
    index_by_cell = {_cell: _cell_index for _cell_index, _cell in enumerate(open_cells)}
    return [
        [
            index_by_cell[(cell_x + _step_x, cell_y + _step_y)] for _step_x, _step_y in STEPS
            if (cell_x + _step_x, cell_y + _step_y) in index_by_cell
        ] for cell_x, cell_y in open_cells
    ]


##
## === PROGRAM MAIN
##


def save_figure(
    *,
    is_open: NDArray[numpy.bool_],
    path_cells: list[tuple[int, int]],
    figure_path: Path,
) -> None:
    fig, ax = mpl_plot.subplots(
        figsize=(0.25 * is_open.shape[0], 0.25 * is_open.shape[1]),
        layout="constrained",
    )
    ax.imshow(
        is_open.T,
        cmap="gray",
        vmin=-0.25,
        origin="lower",
    )
    ax.plot(
        [_cell_x for _cell_x, _ in path_cells],
        [_cell_y for _, _cell_y in path_cells],
        color="orangered",
        linewidth=3.0,
    )
    for cell, color in ((path_cells[0], "royalblue"), (path_cells[-1], "crimson")):
        ax.plot(
            *cell,
            marker="o",
            markersize=10.0,
            color=color,
        )
    ax.axis("off")
    fig.savefig(figure_path, dpi=DOTS_PER_INCH)
    mpl_plot.close(fig)


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task("solving a maze")
    is_open = generate_maze()
    open_cells = [(int(_cell_x), int(_cell_y)) for _cell_x, _cell_y in numpy.argwhere(is_open)]
    shortest_path = find_shortest_path.find_shortest_path(
        positions=open_cells,
        neighbors=find_open_neighbors(open_cells),
        start_index=0,
        end_index=len(open_cells) - 1,
    )
    if shortest_path is None:
        raise RuntimeError("the maze has no solution.")
    figure_path = OUTPUT_DIR / "maze.png"
    save_figure(
        is_open=is_open,
        path_cells=[open_cells[_node_index] for _node_index in shortest_path.node_indices],
        figure_path=figure_path,
    )
    manage_log.log_outcome(
        f"solved in {shortest_path.length:.0f} steps; saved {figure_path}",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
