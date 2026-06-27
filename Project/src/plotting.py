"""
plotting.py

Plotting utilities for photon trajectories and diagnostics in the
two-center Majumdar-Papapetrou spacetime.
"""

import numpy as np
import matplotlib.pyplot as plt

from metric import radii, hamiltonian, normalized_hamiltonian_error
from integrate import get_event_name


def hamiltonian_values_along_solution(sol, params) -> np.ndarray:
    """
    Compute the raw Hamiltonian H(lambda) along a numerical trajectory.
    """
    x = sol.y[0]
    y = sol.y[1]
    px = sol.y[2]
    py = sol.y[3]

    return np.array([
        hamiltonian(xi, yi, pxi, pyi, params)
        for xi, yi, pxi, pyi in zip(x, y, px, py)
    ])


def normalized_hamiltonian_error_along_solution(sol, params) -> np.ndarray:
    """
    Compute the normalized Hamiltonian constraint error along a trajectory.
    """
    x = sol.y[0]
    y = sol.y[1]
    px = sol.y[2]
    py = sol.y[3]

    return np.array([
        normalized_hamiltonian_error(xi, yi, pxi, pyi, params)
        for xi, yi, pxi, pyi in zip(x, y, px, py)
    ])


def _binary_centered_limits(x, y, params, padding_fraction=0.08):
    """
    Return symmetric axis limits centered on the binary midpoint.

    The frame includes:
        - the full trajectory,
        - the launch point,
        - both black hole centers,
        - a minimum visible scale.
    """
    x_values = np.concatenate([x, [-params.a, params.a, 0.0]])
    y_values = np.concatenate([y, [0.0, 0.0, 0.0]])

    max_extent = max(
        np.max(np.abs(x_values)),
        np.max(np.abs(y_values)),
        params.a + 5.0 * params.r_capture,
        1.0,
    )

    max_extent *= 1.0 + padding_fraction

    return (-max_extent, max_extent), (-max_extent, max_extent)


def plot_trajectory(sol, params, show=True):
    """
    Plot the photon trajectory in the x-y plane.

    The plot is always centered on the binary midpoint, with equal x/y limits.
    """
    x = sol.y[0]
    y = sol.y[1]

    event = get_event_name(sol)

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(x, y, lw=1.5, label=f"trajectory: {event}")

    # Black hole centers.
    ax.scatter(
        [-params.a, params.a],
        [0.0, 0.0],
        s=80,
        marker="o",
        label="black hole centers",
    )

    # Initial and final points.
    ax.scatter(x[0], y[0], s=50, marker="x", color="green", label="start")
    ax.scatter(x[-1], y[-1], s=50, marker="x", color="red", label="end")

    xlim, ylim = _binary_centered_limits(x, y, params)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(
        rf"Photon trajectory, $a={params.a:g}$, separation $2a={2 * params.a:g}$"
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.legend()

    if show:
        plt.show()

    return fig, ax


def plot_hamiltonian_along_trajectory(sol, params, normalized=True, show=True):
    """
    Plot the Hamiltonian constraint along the trajectory.

    If normalized=True, plot the dimensionless normalized error.
    If normalized=False, plot the raw Hamiltonian H(lambda).
    """
    lam = sol.t

    fig, ax = plt.subplots(figsize=(8, 4))

    if normalized:
        values = normalized_hamiltonian_error_along_solution(sol, params)

        ax.semilogy(lam, values, lw=1.5)
        ax.set_ylabel(r"$|H| / \left(\frac{1}{2}U^2E^2\right)$")
        ax.set_title("Normalized Hamiltonian constraint error")

    else:
        values = hamiltonian_values_along_solution(sol, params)

        ax.plot(lam, values, lw=1.5)
        ax.axhline(0.0, linestyle="--", label=r"$H=0$")
        ax.set_ylabel(r"$H(\lambda)$")
        ax.set_title("Raw Hamiltonian constraint along trajectory")
        ax.legend()

    ax.set_xlabel(r"Affine parameter $\lambda$")
    ax.grid(True)

    if show:
        plt.show()

    return fig, ax


def plot_distances_to_black_holes(sol, params, show=True):
    """
    Plot the distance from the photon to each black hole along the trajectory.
    """
    lam = sol.t
    x = sol.y[0]
    y = sol.y[1]

    r_left_values = []
    r_right_values = []

    for xi, yi in zip(x, y):
        r_left, r_right = radii(xi, yi, params)
        r_left_values.append(r_left)
        r_right_values.append(r_right)

    r_left_values = np.array(r_left_values)
    r_right_values = np.array(r_right_values)

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.semilogy(lam, r_left_values, label=r"$r_L$")
    ax.semilogy(lam, r_right_values, label=r"$r_R$")
    ax.axhline(
        params.r_capture,
        linestyle="--",
        label=r"$r_\mathrm{capture}$",
    )

    ax.set_xlabel(r"Affine parameter $\lambda$")
    ax.set_ylabel("distance")
    ax.set_title("Distance to each black hole")
    ax.grid(True)
    ax.legend()

    if show:
        plt.show()

    return fig, ax

def plot_fate_map_1d(df, show=True):
    """
    Plot final fate as a function of impact parameter b.
    """
    fate_to_value = {
        "capture_left": -1,
        "capture_right": 1,
        "escape": 0,
        "unclassified": 2,
        "failed": 3,
    }

    values = df["fate"].map(fate_to_value)

    fig, ax = plt.subplots(figsize=(8, 3))

    ax.scatter(df["b"], values, s=12)

    ax.set_xlabel(r"impact parameter $b$")
    ax.set_ylabel("fate")
    ax.set_yticks([-1, 0, 1, 2, 3])
    ax.set_yticklabels([
        "capture left",
        "escape",
        "capture right",
        "unclassified",
        "failed",
    ])
    ax.set_title("Final fate versus impact parameter")
    ax.grid(True)

    if show:
        plt.show()

    return fig, ax


def plot_dwell_time_1d(df, show=True):
    """
    Plot dwell time as a function of impact parameter b.
    """
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(df["b"], df["dwell_time"], marker=".", linestyle="none")

    ax.set_xlabel(r"impact parameter $b$")
    ax.set_ylabel(r"dwell time $\lambda_\mathrm{final}$")
    ax.set_title("Dwell time versus impact parameter")
    ax.grid(True)

    if show:
        plt.show()

    return fig, ax

def plot_multiple_trajectories(df, params, show=True):
    """
    Plot multiple photon trajectories from a scan DataFrame.

    The DataFrame must contain a 'solution' column, as produced by
    scan_neighboring_impact_parameters(..., keep_solutions=True).
    """
    if "solution" not in df.columns:
        raise ValueError("DataFrame must contain a 'solution' column.")

    fig, ax = plt.subplots(figsize=(7, 6))

    all_x = []
    all_y = []

    for _, row in df.iterrows():
        sol = row["solution"]

        x = sol.y[0]
        y = sol.y[1]

        all_x.append(x)
        all_y.append(y)

        label = (
            f"id={int(row['photon_id'])}, "
            f"{row['fate']}"
        )

        ax.plot(x, y, lw=1.2, alpha=0.85, label=label)

        # Mark initial and final points.
        ax.scatter(x[0], y[0], s=25, marker=".", color="green")
        ax.scatter(x[-1], y[-1], s=25, marker="x", color="red")

    # Black hole centers.
    ax.scatter(
        [-params.a, params.a],
        [0.0, 0.0],
        s=90,
        marker="o",
        label="black hole centers",
    )

    # Axis limits centered on the binary midpoint.
    x_values = np.concatenate(all_x + [np.array([-params.a, params.a, 0.0])])
    y_values = np.concatenate(all_y + [np.array([0.0, 0.0, 0.0])])

    max_extent = max(
        np.max(np.abs(x_values)),
        np.max(np.abs(y_values)),
        params.a + 5.0 * params.r_capture,
        1.0,
    )

    max_extent *= 1.08

    ax.set_xlim(-max_extent, max_extent)
    ax.set_ylim(-max_extent, max_extent)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(
        rf"Multi-photon trajectories, $a/M={params.a / params.M:g}$"
    )

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)

    if len(df) <= 10:
        ax.legend(fontsize=8)
    else:
        ax.legend(["trajectories"], fontsize=8)

    if show:
        plt.show()

    return fig, ax