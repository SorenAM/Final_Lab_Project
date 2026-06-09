"""
scans.py

Multi-photon scans for neighboring initial conditions in the
two-center Majumdar-Papapetrou spacetime.
"""

import numpy as np
import pandas as pd

from params import MPParams
from initial_conditions import position_and_angle
from integrate import integrate_geodesic, get_event_name
from metric import hamiltonian, normalized_hamiltonian_error


def scan_neighboring_impact_parameters(
    x0: float,
    b_center: float,
    b_width: float,
    n_photons: int,
    params: MPParams,
    angle: float = 0.0,
    degrees: bool = True,
    keep_solutions: bool = True,
) -> pd.DataFrame:
    """
    Fire a bundle of photons with neighboring impact parameters.

    The photons are launched from x = x0 with y-values centered around
    b_center. Their launch angle is fixed.

    Parameters
    ----------
    x0:
        Initial x-position.

    b_center:
        Central impact parameter.

    b_width:
        Total width of the impact-parameter bundle.

    n_photons:
        Number of photons to launch.

    params:
        Majumdar-Papapetrou model/integration parameters.

    angle:
        Launch angle measured counterclockwise from the +x axis.

    degrees:
        If True, angle is interpreted in degrees.

    keep_solutions:
        If True, store the scipy solution object in the DataFrame.
        This is convenient for plotting, but do not save this column to CSV.

    Returns
    -------
    df:
        DataFrame with one row per photon.
    """
    b_values = np.linspace(
        b_center - 0.5 * b_width,
        b_center + 0.5 * b_width,
        n_photons,
    )

    rows = []

    for i, b in enumerate(b_values):
        state0 = position_and_angle(
            x=x0,
            y=b,
            angle=angle,
            params=params,
            degrees=degrees,
        )

        sol = integrate_geodesic(state0, params)

        x_initial, y_initial, px_initial, py_initial = state0
        x_final, y_final, px_final, py_final = sol.y[:, -1]

        fate = get_event_name(sol)
        if not sol.success:
            fate = "failed"
        elif fate == "none":
            fate = "unclassified"

        row = {
            "photon_id": i,
            "x0": x_initial,
            "b": b,
            "angle": angle,
            "degrees": degrees,
            "fate": fate,
            "dwell_time": sol.t[-1],
            "success": sol.success,
            "message": sol.message,
            "n_steps": len(sol.t),
            "x_final": x_final,
            "y_final": y_final,
            "px_final": px_final,
            "py_final": py_final,
            "H_initial": hamiltonian(
                x_initial,
                y_initial,
                px_initial,
                py_initial,
                params,
            ),
            "H_final": hamiltonian(
                x_final,
                y_final,
                px_final,
                py_final,
                params,
            ),
            "rel_H_initial": normalized_hamiltonian_error(
                x_initial,
                y_initial,
                px_initial,
                py_initial,
                params,
            ),
            "rel_H_final": normalized_hamiltonian_error(
                x_final,
                y_final,
                px_final,
                py_final,
                params,
            ),
        }

        if keep_solutions:
            row["solution"] = sol

        rows.append(row)

    return pd.DataFrame(rows)