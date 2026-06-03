"""
initial_conditions.py

Initial conditions for photon rays.
"""

import numpy as np

from params import MPParams
from metric import U


def momentum_from_direction(
    x: float,
    y: float,
    nx: float,
    ny: float,
    params: MPParams,
) -> tuple[float, float]:
    """
    Construct momenta px, py for a photon at position (x, y)
    moving in spatial direction (nx, ny), while satisfying H = 0.

    The direction vector is normalized.
    """
    norm = np.sqrt(nx**2 + ny**2)

    if norm == 0:
        raise ValueError("Direction vector cannot be zero.")

    nx = nx / norm
    ny = ny / norm

    Uval = U(x, y, params)
    p_mag = params.E * Uval**2

    px = p_mag * nx
    py = p_mag * ny

    return px, py


def incoming_from_left(
    x0: float,
    impact_b: float,
    params: MPParams,
) -> np.ndarray:
    """
    Photon launched from x = x0 with y = impact_b,
    initially moving in the +x direction.
    """
    x = x0
    y = impact_b

    px, py = momentum_from_direction(
        x=x,
        y=y,
        nx=1.0,
        ny=0.0,
        params=params,
    )

    return np.array([x, y, px, py], dtype=float)


def incoming_from_right(
    x0: float,
    impact_b: float,
    params: MPParams,
) -> np.ndarray:
    """
    Photon launched from x = x0 with y = impact_b,
    initially moving in the -x direction.
    """
    x = x0
    y = impact_b

    px, py = momentum_from_direction(
        x=x,
        y=y,
        nx=-1.0,
        ny=0.0,
        params=params,
    )

    return np.array([x, y, px, py], dtype=float)