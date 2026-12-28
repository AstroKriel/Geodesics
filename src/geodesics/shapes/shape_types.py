## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Callable
from typing import TypeAlias

## third-party
from numba import extending as numba_extending

##
## === TYPE ALIASES
##

## takes x, y, z of one point, and returns a value that is zero on the surface and negative inside; compiled with `numba`
ShapeFn: TypeAlias = Callable[[float, float, float], float]

##
## === VALIDATION
##


def ensure_shape_fn_is_compiled(
    shape_fn: ShapeFn,
) -> None:
    shape_fn_is_compiled = numba_extending.is_jitted(shape_fn)
    if not shape_fn_is_compiled:
        raise TypeError("`shape_fn` must be compiled; put `@numba.njit` on the line above its definition.")


## } MODULE
