"""GNSS related functions.

This module provides scaffold code for parts of Assignment 2. You may need
to write additional functions in this module where need be.
"""
from typing import List, Tuple
import numpy as np
import spacetools.constants as const


def solve_GNSS_position(
    gnss_measurements: List[Tuple[np.ndarray, float]],
    x_init: np.ndarray = np.zeros(4,),
    weight: np.ndarray = None,
    max_iter: int = 20,
    tol: float = 1e-6
) -> np.ndarray:
    """Solves for the ECEF position and clock bias of a GNSS receiver.

    Args:
        gnss_measurements (List[Tuple[np.ndarray, float]]): List of GNSS measurements,
            where each GNSS measurement is a Tuple containing the ECEF position of a
            GNSS satellite and the pseudo-range of the GNSS receiver to the satellite.
        x_init (np.ndarray, optional): Initial guess for the GNSS receiver state vector
            i.e. [x, y, z, clock_bias]. Defaults to np.zeros((4,1)).
        weight (np.ndarray, optional): Weighting matrix for the least squares solution
            with the dimensions (N, N) where N is the number of gnss_measurements. If None,
            the identity matrix will be used. Defaults to np.eye(N).
        max_iter (int, optional): Maximum number of iterations for the optimization. Defaults to 20.
        tol (float, optional): Tolerance for solution convergence. Defaults to 1e-6.

    Returns:
        np.ndarray: Estimated ECEF position and clock bias of the GNSS receiver.
    """
    N = len(gnss_measurements)

    # Input Validation
    if N < 4:
        raise ValueError("At least 4 GNSS measurements are required for a valid solution.")
    if weight is None:
        weight = np.eye(N)
    elif weight.shape != (N, N):
        raise ValueError("Weight matrix must be of shape (N, N) where N is the number of GNSS measurements.")

    pseudoranges = np.array([m[1] for m in gnss_measurements])

    # TODO: Implement non-linear least squares
    x_est = np.array(x_init, dtype=float).copy()
    for _ in range(max_iter):
        H = GNSS_jacobian(gnss_measurements, x_est)
        rho_pred = GNSS_measurement_model(gnss_measurements, x_est)
        residual = pseudoranges - rho_pred

        # Weighted least squares update
        delta_x = np.linalg.inv(H.T @ weight @ H) @ (H.T @ weight @ residual)
        x_est = x_est + delta_x

        if np.linalg.norm(delta_x) < tol:
            break

    return x_est


def GNSS_jacobian(
    gnss_measurements: List[Tuple[np.ndarray, float]],
    x_est: np.ndarray
) -> np.ndarray:
    N = len(gnss_measurements)
    x, y, z, _ = x_est
    jacobian = np.empty((N, 4))

    for i, (sat_ecef, _) in enumerate(gnss_measurements):
        X_sat, Y_sat, Z_sat = sat_ecef
        dx = x - X_sat
        dy = y - Y_sat
        dz = z - Z_sat
        rho = np.sqrt(dx**2 + dy**2 + dz**2)

        jacobian[i, 0] = dx / rho
        jacobian[i, 1] = dy / rho
        jacobian[i, 2] = dz / rho
        jacobian[i, 3] = const.c

    return jacobian

def GNSS_measurement_model(
    gnss_measurements: List[Tuple[np.ndarray, float]],
    x_est: np.ndarray,
    gauss_noise : float = 2
) -> np.ndarray:
    N = len(gnss_measurements)
    pseudorange_pred = np.empty(N,)
    x_ecef = x_est[:3]
    clock_bias = x_est[3]

    for i, (sat_ecef, _) in enumerate(gnss_measurements):
        geometric_range = np.linalg.norm(sat_ecef - x_ecef)
        pseudorange_pred[i] = geometric_range + const.c * clock_bias + gauss_noise/1000

    return pseudorange_pred