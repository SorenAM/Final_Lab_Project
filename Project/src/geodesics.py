"""
geodesics.py

Hamiltonian equations of motion for null geodesics in the
two-center Majumdar-Papapetrou spacetime.
"""

import numpy as np

from params import MPParams
from metric import U, grad_U


def rhs(lam: float, state: np.ndarray, params: MPParams) -> np.ndarray:
    """
    Right-hand side of the null geodesic ODE system.

    State vector:

        state = [x, y, px, py]

    Returns:

        dstate/dlambda
    """
    x, y, px, py = state

    Uval = U(x, y, params)
    dU_dx, dU_dy = grad_U(x, y, params)

    E = params.E
    p_squared = px**2 + py**2

    dx_dlam = Uval ** (-2) * px
    dy_dlam = Uval ** (-2) * py

    factor = E**2 * Uval + Uval ** (-3) * p_squared

    dpx_dlam = factor * dU_dx
    dpy_dlam = factor * dU_dy

    return np.array([dx_dlam, dy_dlam, dpx_dlam, dpy_dlam])