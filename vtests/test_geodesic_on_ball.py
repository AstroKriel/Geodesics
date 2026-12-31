## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import matplotlib.pyplot as mpl_plot
import numpy

## personal
from hlidskjalf.scene_types import Box, FloatArray

## local
from geodesics.meshes import create_mesh
from geodesics.meshes.mesh_types import Mesh
from geodesics.paths import find_geodesic
from geodesics.shapes import create_shapes

##
## === EXACT SOLUTION
##


def compute_great_circle_length(
    *,
    start_point: FloatArray,
    end_point: FloatArray,
) -> float:
    """Compute the length of the shortest path between two points on a ball of radius 1."""
    cos_angle = float(
        numpy.dot(start_point, end_point) / (numpy.linalg.norm(start_point) * numpy.linalg.norm(end_point)),
    )
    return float(
        numpy.arccos(
            numpy.clip(
                cos_angle,
                -1.0,
                1.0,
            ),
        ),
    )


def compute_vertex_error(
    mesh: Mesh,
) -> float:
    """Compute the root mean square (RMS) distance from the vertices to a ball of radius 1."""
    distances = numpy.linalg.norm(mesh.vertices, axis=1) - 1.0
    return float(numpy.sqrt(numpy.mean(distances**2)))


##
## === GEODESIC ON A BALL TEST
## the vertices should approach the ball at second order, and paths along the edges should stay close to great circles.
##


class TestGeodesicOnBall:

    def __init__(
        self,
    ) -> None:
        self.cell_counts: list[int] = [10, 20, 40]
        self.num_paths: int = 40
        self.seed: int = 0
        self.expected_order: float = 2.0
        self.order_tolerance: float = 0.2
        ## limits on the length of a path along the edges, as a fraction of the great circle
        self.min_length_ratio: float = 0.98
        self.max_length_ratio: float = 1.30
        self.max_mean_length_ratio: float = 1.10

    def _compute_length_ratios(
        self,
        mesh: Mesh,
    ) -> list[float]:
        """Compare paths between random points, at least a radius apart, with the great circles between their ends."""
        random_generator = numpy.random.default_rng(self.seed)
        length_ratios: list[float] = []
        while len(length_ratios) < self.num_paths:
            directions = random_generator.standard_normal((2, 3))
            directions /= numpy.linalg.norm(
                directions,
                axis=1,
                keepdims=True,
            )
            if numpy.linalg.norm(directions[1] - directions[0]) < 1.0:
                continue
            (start_x, start_y, start_z), (end_x, end_y, end_z) = directions.tolist()
            geodesic = find_geodesic.find_geodesic(
                mesh,
                start_point=(start_x, start_y, start_z),
                end_point=(end_x, end_y, end_z),
            )
            exact_length = compute_great_circle_length(
                start_point=geodesic.points[0],
                end_point=geodesic.points[-1],
            )
            length_ratios.append(geodesic.length / exact_length)
        return length_ratios

    def _save_figure(
        self,
        *,
        vertex_errors: list[float],
        ratios_by_count: list[list[float]],
    ) -> None:
        figure_path = Path(__file__).parent.parent / "figures" / "geodesic_on_ball.png"
        figure_path.parent.mkdir(exist_ok=True)
        fig, (error_ax, length_ax) = mpl_plot.subplots(
            ncols=2,
            figsize=(10.0, 4.0),
            layout="constrained",
        )
        error_ax.loglog(self.cell_counts, vertex_errors, "o-", label="measured")
        reference_errors = [
            vertex_errors[0] * (self.cell_counts[0] / _count)**2 for _count in self.cell_counts
        ]
        error_ax.loglog(self.cell_counts, reference_errors, "k--", label="second order")
        error_ax.set_ylabel("RMS distance from the vertices to the ball")
        error_ax.legend()
        for num_cells, length_ratios in zip(self.cell_counts, ratios_by_count, strict=True):
            length_ax.semilogx(
                [num_cells] * len(length_ratios),
                length_ratios,
                "o",
                color="C0",
                alpha=0.3,
            )
        length_ax.semilogx(
            self.cell_counts,
            [float(numpy.mean(_length_ratios)) for _length_ratios in ratios_by_count],
            "o-",
            color="C1",
            label="mean",
        )
        length_ax.axhline(
            1.0,
            color="k",
            linestyle="--",
            label="great circle",
        )
        length_ax.set_ylabel("length of the path / great circle")
        length_ax.legend()
        for ax in (error_ax, length_ax):
            ax.set_xlabel("number of cells along each side")
        fig.savefig(figure_path, dpi=200)
        mpl_plot.close(fig)

    def run(
        self,
    ) -> None:
        vertex_errors: list[float] = []
        ratios_by_count: list[list[float]] = []
        for num_cells in self.cell_counts:
            mesh = create_mesh.create_mesh(
                create_shapes.create_ball(radius=1.0),
                bounds=Box(
                    lower_corner=(-1.2, -1.2, -1.2),
                    upper_corner=(1.2, 1.2, 1.2),
                ),
                num_cells=num_cells,
            )
            vertex_errors.append(compute_vertex_error(mesh))
            ratios_by_count.append(self._compute_length_ratios(mesh))
        self._save_figure(
            vertex_errors=vertex_errors,
            ratios_by_count=ratios_by_count,
        )
        measured_order = float(numpy.log2(vertex_errors[-2] / vertex_errors[-1]))
        order_error = abs(measured_order - self.expected_order)
        assert order_error < self.order_tolerance, f"expected order {self.expected_order}; got {measured_order:.3f}."
        for num_cells, length_ratios in zip(self.cell_counts, ratios_by_count, strict=True):
            assert min(
                length_ratios,
            ) > self.min_length_ratio, f"{num_cells} cells: got a ratio of {min(length_ratios):.3f}."
            assert max(
                length_ratios,
            ) < self.max_length_ratio, f"{num_cells} cells: got a ratio of {max(length_ratios):.3f}."
            mean_length_ratio = float(numpy.mean(length_ratios))
            assert mean_length_ratio < self.max_mean_length_ratio, f"{num_cells} cells: got a mean of {mean_length_ratio:.3f}."


##
## === ENTRY POINT
##

if __name__ == "__main__":
    TestGeodesicOnBall().run()

## } V-TEST
