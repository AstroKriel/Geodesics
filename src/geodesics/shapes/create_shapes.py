## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numba
import numpy

## local
from geodesics.shapes.shape_types import ShapeFn

##
## === GLOBAL PARAMS
##

## a point that gets further out than this never comes back, so it is outside the Mandelbulb
ESCAPE_RADIUS: float = 2.0

##
## === CLOSED SHAPES
## every function in this file returns a compiled function; the parameters are fixed when it is created.
##


def create_ball(
    radius: float = 1.0,
) -> ShapeFn:

    @numba.njit(error_model="numpy")
    def ball_fn(
        x: float,
        y: float,
        z: float,
    ) -> float:
        return numpy.sqrt(x**2 + y**2 + z**2) - radius

    return ball_fn


def create_box(
    half_width: float = 1.0,
) -> ShapeFn:

    @numba.njit(error_model="numpy")
    def box_fn(
        x: float,
        y: float,
        z: float,
    ) -> float:
        return max(abs(x), abs(y), abs(z)) - half_width

    return box_fn


def create_goursat_tangle(
    *,
    a: float = 0.0,
    b: float = -5.0,
    c: float = 11.8,
) -> ShapeFn:
    """Create Goursat's quartic surface, `x^4 + y^4 + z^4 + a r^4 + b r^2 + c = 0`; by default it looks like a cube with tunnels through its faces."""

    @numba.njit(error_model="numpy")
    def goursat_tangle_fn(
        x: float,
        y: float,
        z: float,
    ) -> float:
        squared_radius = x**2 + y**2 + z**2
        return x**4 + y**4 + z**4 + a * squared_radius**2 + b * squared_radius + c

    return goursat_tangle_fn


def create_mandelbulb(
    *,
    power: float = 8.0,
    num_iterations: int = 10,
) -> ShapeFn:
    """Create the Mandelbulb fractal, with its poles along the z axis; the values estimate the distance to its surface."""

    @numba.njit(error_model="numpy")
    def mandelbulb_fn(
        x: float,
        y: float,
        z: float,
    ) -> float:
        point_x, point_y, point_z = x, y, z
        radius = numpy.sqrt(x**2 + y**2 + z**2)
        radius_derivative = 1.0
        for _ in range(num_iterations):
            ## the angles are undefined at the centre, which is inside
            if radius > ESCAPE_RADIUS or radius == 0.0:
                break
            polar_angle = power * numpy.arccos(point_z / radius)
            azimuthal_angle = power * numpy.arctan2(point_y, point_x)
            radius_derivative = power * radius**(power - 1.0) * radius_derivative + 1.0
            powered_radius = radius**power
            point_x = x + powered_radius * numpy.sin(polar_angle) * numpy.cos(azimuthal_angle)
            point_y = y + powered_radius * numpy.sin(polar_angle) * numpy.sin(azimuthal_angle)
            point_z = z + powered_radius * numpy.cos(polar_angle)
            radius = numpy.sqrt(point_x**2 + point_y**2 + point_z**2)
        if radius == 0.0:
            return -1.0
        return 0.5 * numpy.log(radius) * radius / radius_derivative

    return mandelbulb_fn


##
## === SHAPES THAT REPEAT FOREVER
##


def create_gyroid(
    *,
    wavenumber: float = 1.0,
    phase: float = 0.0,
) -> ShapeFn:
    """Create a gyroid, which divides space into two interlocking tunnels; it repeats every `2 pi / wavenumber`."""

    @numba.njit(error_model="numpy")
    def gyroid_fn(
        x: float,
        y: float,
        z: float,
    ) -> float:
        angle_x = wavenumber * x + phase
        angle_y = wavenumber * y + phase
        angle_z = wavenumber * z + phase
        return (
            numpy.sin(angle_x) * numpy.cos(angle_y) + numpy.sin(angle_y) * numpy.cos(angle_z) +
            numpy.sin(angle_z) * numpy.cos(angle_x)
        )

    return gyroid_fn


def create_tunnels(
    wavenumber: float = 1.0,
) -> ShapeFn:
    """Create a lattice of tunnels along all three axes, close to Schwarz's P surface; it repeats every `2 pi / wavenumber`."""

    @numba.njit(error_model="numpy")
    def tunnels_fn(
        x: float,
        y: float,
        z: float,
    ) -> float:
        return numpy.cos(wavenumber * x) + numpy.cos(wavenumber * y) + numpy.cos(wavenumber * z)

    return tunnels_fn


## } MODULE
