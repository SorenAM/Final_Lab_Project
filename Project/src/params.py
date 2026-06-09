"""
params.py

Parameters for the Majumdar-Papapetrou two black hole system and geodesic integration.
"""

from dataclasses import dataclass

@dataclass
class MPParams:
    M: float = 1.0
    a: float = 1.0
    E: float = 1.0

    r_capture: float = 1e-2
    r_escape: float = 100.0
    lambda_max: float = 10000.0

    rtol: float = 1e-9
    atol: float = 1e-11
    max_step: float = 0.1