"""
classify.py

Trajectory classification utilities for photon scattering.
"""

from integrate import get_event_name


def classify_solution(sol) -> str:
    """
    Classify an integrated photon trajectory.

    Returns one of:
        capture_left
        capture_right
        escape
        unclassified
        failed
    """
    if not sol.success:
        return "failed"

    event = get_event_name(sol)

    if event == "none":
        return "unclassified"

    return event


def dwell_time(sol) -> float:
    """
    Return the final affine parameter reached by the trajectory.
    """
    return sol.t[-1]