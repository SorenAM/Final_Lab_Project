"""
integrate.py

Numerical integration for null geodesics in the two-center
Majumdar-Papapetrou spacetime.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.integrate._ivp.ivp import OdeResult

from params import MPParams
from geodesics import rhs
from metric import radii


EVENT_NAMES = [
    "capture_left",
    "capture_right",
    "escape",
]


def make_capture_left_event(params: MPParams):
    """
    Event function for capture by the left black hole at x = -a.
    Triggers when r_left = params.r_capture.
    """

    def capture_left_event(lam: float, state: np.ndarray) -> float:
        x, y, px, py = state
        r_left, r_right = radii(x, y, params)
        return r_left - params.r_capture

    capture_left_event.terminal = True
    capture_left_event.direction = -1

    return capture_left_event


def make_capture_right_event(params: MPParams):
    """
    Event function for capture by the right black hole at x = +a.
    Triggers when r_right = params.r_capture.
    """

    def capture_right_event(lam: float, state: np.ndarray) -> float:
        x, y, px, py = state
        r_left, r_right = radii(x, y, params)
        return r_right - params.r_capture

    capture_right_event.terminal = True
    capture_right_event.direction = -1

    return capture_right_event


def make_escape_event(params: MPParams):
    """
    Event function for escape to large radius.
    Triggers when sqrt(x^2 + y^2) = params.r_escape.
    """

    def escape_event(lam: float, state: np.ndarray) -> float:
        x, y, px, py = state
        r = np.sqrt(x**2 + y**2)
        return params.r_escape - r

    escape_event.terminal = True
    escape_event.direction = -1

    return escape_event


def integrate_geodesic(
    state0: np.ndarray,
    params: MPParams,
    dense_output: bool = False,
) -> OdeResult:
    """
    Integrate a single null geodesic from an initial state.

    Parameters
    ----------
    state0:
        Initial state vector [x, y, px, py].
    params:
        Majumdar-Papapetrou model and solver parameters.
    dense_output:
        Whether to store a continuous interpolating solution.
        
    Returns
    -------
    sol:
        scipy.integrate.solve_ivp result object.
    """
    events = [
        make_capture_left_event(params),
        make_capture_right_event(params),
        make_escape_event(params),
    ]

    sol = solve_ivp(
        fun=lambda lam, state: rhs(lam, state, params),
        t_span=(0.0, params.lambda_max),
        y0=state0,
        events=events,
        rtol=params.rtol,
        atol=params.atol,
        max_step=params.max_step,
        dense_output=dense_output,
    )

    return sol


def get_event_name(sol: OdeResult) -> str:
    """
    Return the name of the terminal event, if one occurred.

    Returns one of:
        'capture_left', 'capture_right', 'escape', or 'none'
    """
    if sol.t_events is None:
        return "none"

    for event_name, event_times in zip(EVENT_NAMES, sol.t_events):
        if len(event_times) > 0:
            return event_name

    return "none"