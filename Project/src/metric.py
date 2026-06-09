"""
metric.py

Geometry and Hamiltonian utilities for null geodesics in the
two-center Majumdar-Papapetrou spacetime restricted to the z = 0 plane.
"""

# from __future__ import annotations

import numpy as np

from params import MPParams


def radii(x: float, y: float, params: MPParams) -> tuple[float, float]:
    """
    Radii r_left and r_right from the two black holes to the point (x, y)
    """
    a = params.a

    r_left = np.sqrt((x + a) ** 2 + y**2)
    r_right = np.sqrt((x - a) ** 2 + y**2)

    return r_left, r_right


def U(x: float, y: float, params: MPParams) -> float:
    """
    Majumdar-Papapetrou potential U(x, y) for two equal-mass black holes.
    """
    M = params.M

    r_left, r_right = radii(x, y, params)

    return 1.0 + M / r_left + M / r_right

def grad_U(x: float, y: float, params: MPParams) -> tuple[float, float]:
    """
    Gradient of the M-P potential U(x, y) using analytic differentiation.
    """
    M = params.M
    a = params.a

    dx_left = x + a
    dx_right = x - a

    r_left = np.sqrt(dx_left**2 + y**2)
    r_right = np.sqrt(dx_right**2 + y**2)

    dU_dx = -M * dx_left / r_left**3 - M * dx_right / r_right**3
    dU_dy = -M * y / r_left**3 - M * y / r_right**3

    return dU_dx, dU_dy

def hamiltonian(
    x: float,
    y: float,
    px: float,
    py: float,
    params: MPParams,
) -> float:
    """
    Null geodesic Hamiltonian in the z = 0 plane.
    """
    Uval = U(x, y, params)
    E = params.E

    p_squared = px**2 + py**2

    H = 0.5 * (-Uval**2 * E**2 + Uval ** (-2) * p_squared)

    return H

def normalized_hamiltonian_error(
    x: float,
    y: float,
    px: float,
    py: float,
    params: MPParams,
) -> float:
    """
    Dimensionless Hamiltonian constraint error.
    """
    Uval = U(x, y, params)
    H = hamiltonian(x, y, px, py, params)

    scale = 0.5 * Uval**2 * params.E**2

    return abs(H) / scale