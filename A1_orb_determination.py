"""
A1_orb_determination: Orbital determination functions (gibbs, lambert and Gauss methods)
"""

from typing import Tuple
from matplotlib import pyplot as plt
import numpy as np
import spacetools.constants as const

# The import path may need to change depending on your file structure
from A1_form import stumpff_S, stumpff_C
import A1_universal as uni
import A1_vec_transforms as vt


def gibbs(r1: np.ndarray, r2: np.ndarray, r3: np.ndarray, mu: float, prograde = True) -> np.ndarray:
    """Performs Gibbs method of orbit determination. 

    Note: Make sure the units of all inputs are consistent.

    Args:
        r1 (np.ndarray): First ECI vector
        r2 (np.ndarray): Second ECI vector
        r3 (np.ndarray): Third ECI vector
        mu (float): Gravitational constant of the primary body.

    Returns:
        np.ndarray: The velocity vector at the second observation.
    """
    # All equation numbers are from Orbital Mechanics for Engineering Students
    r1_mag = np.linalg.norm(r1)
    r2_mag = np.linalg.norm(r2)
    r3_mag = np.linalg.norm(r3)

    C12 = np.cross(r1, r2)
    C23 = np.cross(r2, r3)
    C31 = np.cross(r3, r1)

    # Intermediate equations
    N = r1_mag * C23 + r2_mag * C31 + r3_mag * C12    # TODO: Equation (5.13)
    D = C12 + C23 + C31     # TODO: Equation (5.14)
    S = r1 * (r2_mag - r3_mag) + r2 * (r3_mag - r1_mag) + r3 * (r1_mag - r2_mag)      # TODO: Equation (5.21)

    # Compute the velocity vector at r2
    N_mag = np.linalg.norm(N)
    D_mag = np.linalg.norm(D)

    v2 = np.sqrt(mu/(N_mag * D_mag)) * (np.cross(D,r2)/r2_mag + S)    # TODO: Equation (5.22)

    h_vector = np.cross(r2, v2)

    if prograde and h_vector[2] < 0:
        # Wrong direction - flip the velocity
        v2 = -v2
    elif not prograde and h_vector[2] > 0:
        # Wrong direction - flip the velocity  
        v2 = -v2
        
    return v2

def lambert(
    r1: np.ndarray,
    r2: np.ndarray,
    dt: float,
    mu: float,
    is_prograde: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Solves Lambert's problem by finding the required velocity vectors at r1 and r2.

    Note: The units of r1, r2 and mu must be consistent.

    Args:
        r1 (np.ndarray): Starting position vector (km)
        r2 (np.ndarray): Ending position vector (km)
        dt (float): Time of flight between r1 and r2 (s)
        mu (float): Gravitational constant
        is_prograde (bool): True if the orbit is prograde, False if retrograde.

    Returns:
        tuple[np.ndarray, np.ndarray]: The velocity vectors at r1 and r2.
    """
    
    z = uni.universal_variable_from_r(r1, r2, dt, mu, is_prograde)
    
    f, g, fdot, gdot = uni.lagrange_coefficients_universal(r1, r2, mu, z, is_prograde)

    v1 = (1/g) * (r2 - f*r1)
    v2 = fdot*r1 + (gdot/g) * (r2 - f*r1)
    
    print(r2, v2)
    
    return v1, v2

def gauss(
    obs1: Tuple[np.ndarray, np.ndarray, float],
    obs2: Tuple[np.ndarray, np.ndarray, float],
    obs3: Tuple[np.ndarray, np.ndarray, float],
    mu: float,
    tol: float = 1e-8,
    max_iter: float = 50,
) -> np.ndarray:
    """Performs Gauss' method of angle only orbit determination.

    Each observation consists of a bearing (unit) vector from the ground station,
    the ground station's ECI position, and relative timestamp in seconds. Absolute
    UTC isn't required, timestamps need only reflect correct time intervals
    e.g. t1 = 6, t2 = 7, t3 = 8 is valid if all measurements were taken
    one second apart, even if in reality, t2 = 25-07-2025 12:54:05.28.   

    WARNING: obs1, obs2 and obs3 must not lie on the same plane. This is previously checked
    in function random_state_vector (see A1_computation.py)

    Args:
        obs1 (Tuple[np.ndarray, np.ndarray, float]): First observation
        obs2 (Tuple[np.ndarray, np.ndarray, float]): Second observation
        obs3 (Tuple[np.ndarray, np.ndarray, float]): Third observation
        mu (float): Gravitational parameter of the primary body

    Returns:
        np.ndarray: ECI velocity vector at the second observation.
    """
    # Unpack observation (bearing, GS ECEF and time)
    q1, R1_ecef, t1 = obs1
    q2, R2_ecef, t2 = obs2
    q3, R3_ecef, t3 = obs3
    
    # Time intervals
    tau_1 = t1 - t2
    tau_3 = t3 - t2
    tau = tau_3 - tau_1
    
    print(tau_1, tau_3, tau)

    R1 = vt.eci_to_ecef(R1_ecef, const.ROT_V_EARTH, t1, reverse=True)
    R2 = vt.eci_to_ecef(R2_ecef, const.ROT_V_EARTH, t2, reverse=True)
    R3 = vt.eci_to_ecef(R3_ecef, const.ROT_V_EARTH, t3, reverse=True)

    # Cross products for D matrix elements
    p1 = np.cross(q2, q3)
    p2 = np.cross(q1, q3)
    p3 = np.cross(q1, q2)

    print(f"R1, R2, R3: {R1}, {R2}, {R3}")

    D0 = np.dot(q1, p1)
    
    R2_mag2 = np.dot(R2, R2)

    # D matrix elements
    D11, D12, D13 = np.dot(R1, p1), np.dot(R1, p2), np.dot(R1, p3)
    D21, D22, D23 = np.dot(R2, p1), np.dot(R2, p2), np.dot(R2, p3)
    D31, D32, D33 = np.dot(R3, p1), np.dot(R3, p2), np.dot(R3, p3)


    # Initial estimates using simplified f,g series (Curtis Eq 5.99-5.100)
    A = (1/D0) * (-D12 * (tau_3/tau) + D22 + D32 * (tau_1/tau))
    B = (1/(6*D0)) * (D12 * (tau_3**2 - tau**2) * (tau_3/tau) + 
                      D32 * (tau**2 - tau_1**2) * (tau_1/tau))
    E = np.dot(R2, q2)
    
    a = -(A**2 + 2 * A * E + R2_mag2)     # TODO: Equation (5.117a)
    b = -2 * mu * B * (A + E)     # TODO: Equation (5.117b)
    c = -(mu**2 * B**2)     # TODO: Equation (5.117c)
    
    # Initial estimate (approximating to known radius of satellite orbit)
    r2 = const.R_EARTH/1000 + 5000

    # Newton-Rhapson to determin r2 value
    for i in range(max_iter):
        F = r2**8 + a*r2**6 + b*r2**3 + c
        dFdr = 8*r2**7 + 6*a*r2**5 + 3*b*r2**2
        delta = F/dFdr
        r2_new = r2 -  delta
        print(f"Current r2 {r2_new}, Update: {delta}")

        # Check convergence
        if abs(r2_new - r2) < tol:
            r2 = r2_new
            print(f"Converged in {i+1} iterations: r2 = {r2}")
            break

        r2 = r2_new
    else:
        print("Warning: Newton-Raphson did not converge.")

    
    # Calculate slant ranges
    rho1 = (1/D0) * ((6*(D31*(tau_1/tau_3) + D21*(tau/tau_3)) * r2**3 + 
                      mu * D31 * (tau**2 - tau_1**2) * (tau_1/tau_3))/(6 * r2**3 + mu * (tau**2 - tau_3**2)) - D11)              # Equation (5.113)
    rho2 = A + (mu * B)/r2**3    # Equation (5.112a)
    rho3 = (1/D0) * ((6*(D13*(tau_3/tau_1) - D23*(tau/tau_1)) * r2**3 +
                      mu * D13 * (tau**2 - tau_3**2) * (tau_3/tau_1))/(6 * r2**3 + mu * (tau**2 - tau_1**2)) - D33)            # Equation (5.114)
    
    # Calculate consequent position vectors
    r1_vec = R1 + rho1 * q1     # Equation (5.86a)
    r2_vec = R2 + rho2 * q2     # Equation (5.86b)
    r3_vec = R3 + rho3 * q3     # Equation (5.86c)
    print(f"Magnitude r1: {np.linalg.norm(r1_vec)}")
    print(f"Magnitude r2: {np.linalg.norm(r2_vec)}")
    print(f"Magnitude r3: {np.linalg.norm(r3_vec)}\n")
        
    # Lagrangian coefficients
    f1 = 1 - 0.5 * (mu * tau_1**2)/(r2**3)     # Equation (5.99a)
    f3 = 1 - 0.5 * (mu * tau_3**2)/(r2**3)     # Equation (5.99b)
    g1 = tau_1 - (1/6) * (mu * tau_1**3)/(r2**3)     # Equation (5.100a)
    g3 = tau_3 - (1/6) * (mu * tau_3**3)/(r2**3)     # Equation (5.100b)
    
    # Velocity of second-point position vector to hence find orbital elements
    v2 = (1/(f1 * g3 - f3 * g1)) * (-f3 * r1_vec + f1 * r3_vec)     # Equation (5.118)

    # ---- IMPROVEMENT ALGORITHM ----
    # Improve initial estimate to get more accurate orbital elements

    # Store initial values for iteration
    print(f"Initial slant ranges: rho1={rho1:.3f}, rho2={rho2:.3f}, rho3={rho3:.3f}")
    rho_new = np.array([rho1, rho2, rho3])
    rho_old = np.zeros(3)

    # Initialize v2 with your initial guess
    v2_current = v2
    print(f"Initial velocity: {v2_current}")
    print(f"Initial radial magnitude: {np.linalg.norm(r2)}")

    for iteration in range(max_iter):
        # Compute positions based on current rho
        r1_vec = rho_new[0] * q1 + R1
        r2_vec = rho_new[1] * q2 + R2
        r3_vec = rho_new[2] * q3 + R3

        # Check convergence
        if np.all(np.abs(rho_new - rho_old) < tol):
            break

        # Save old rho for damping
        rho_old_copy = rho_new.copy()

        # Compute f,g using the current r2 and v2 vectors
        f1_new, g1_new = uni.universal_anomaly(r2_vec, v2_current, tau_1, mu)
        f3_new, g3_new = uni.universal_anomaly(r2_vec, v2_current, tau_3, mu)

        # Compute c coefficients
        denom = f1_new * g3_new - f3_new * g1_new
        c1 = g3_new / denom
        c3 = -g1_new / denom

        # Compute updated slant ranges
        rho_update = np.zeros(3)
        rho_update[0] = (1/D0) * (-D11 + (1/c1) * D21 - (c3/c1) * D31)
        rho_update[1] = (1/D0) * (-c1 * D12 + D22 - c3 * D32)
        rho_update[2] = (1/D0) * (-(c1/c3) * D13 + (1/c3) * D23 - D33)

        # Apply damping
        alpha = 0.5
        rho_new = alpha * rho_update + (1 - alpha) * rho_old_copy
        rho_new = np.abs(rho_new)

        # Update velocity based on the new rho
        r1_vec = rho_new[0] * q1 + R1
        r3_vec = rho_new[2] * q3 + R3
        v2_current = (-f3_new * r1_vec + f1_new * r3_vec) / denom

        # Print iteration info
        print(f"Iteration {iteration}: rho = {rho_new}, v2 = {np.linalg.norm(v2_current)} km/s")

        # Update rho_old for next iteration
        rho_old = rho_old_copy

    # Final positions and velocity
    r2_final = rho_new[1] * q2 + R2
    r1_final = rho_new[0] * q1 + R1
    r3_final = rho_new[2] * q3 + R3
    v2_final = v2_current
    print(r2_final, v2_final)
    
    r2_final, v2_final
    
    return r2_final, v2_final
