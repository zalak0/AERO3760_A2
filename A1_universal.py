"""
A1_universal: Functions that calculate constants based on universal variable
"""

import numpy as np
from A1_form import stumpff_C, stumpff_S


def lagrange_coefficients_universal(
    r1: np.ndarray,
    r2: np.ndarray,
    mu: float,
    z: float,
    is_prograde: bool
) -> tuple[float, float, float, float]:
    """ Calculates the lagrangian coefficients using 2 position vectors (Used for Lambert's Method)

    Args:
        r1 (np.ndarray): Starting position vector
        r2 (np.ndarray): Ending position vector
        mu (float): Gravitational parameter of the primary body
        z (float): _description_
        is_prograde (bool): True if the orbit is prograde, False if retrograde.

    Returns:
        tuple: returns lagragian coefficients f, g, fdot, gdot
    """
    r1_mag = np.linalg.norm(r1)
    r2_mag = np.linalg.norm(r2)

    # -------------------- Find the change in true anomaly from r1 to r2
    norm_vec = np.cross(r1, r2)     # Vector normal to the orbital plane

    # TODO: Equation (5.26) Hint: be careful of radians
    if (is_prograde and norm_vec[2] >= 0) or (not is_prograde and norm_vec[2] < 0):
        delta_theta = np.arccos(np.dot(r1, r2) / (r1_mag * r2_mag))
    else:
        delta_theta = 2 * np.pi - np.arccos(np.dot(r1, r2) / (r1_mag * r2_mag)) 
    
    # -------------------- Calculate the Lagrange Coefficients
    Sz = stumpff_S(z)
    Cz = stumpff_C(z)

    A = np.sin(delta_theta) * np.sqrt((r1_mag * r2_mag)/(1 - np.cos(delta_theta)))     # TODO: Equation (5.35)
    y = r1_mag + r2_mag + A * ((z * Sz -1)/(np.sqrt(Cz)))     # TODO: Equation (5.38)

    # TODO: Equations(5.46a-d)
    f = 1- y/(r1_mag)
    g = A * np.sqrt(y/mu)
    fdot = (np.sqrt(mu)/(r1_mag * r2_mag)) * np.sqrt(y/Cz) * (z * Sz -1)
    gdot = 1 - y/(r2_mag)

    return f, g, fdot, gdot

def universal_variable_from_r(
    r1: np.ndarray,
    r2: np.ndarray,
    dt: float,
    mu: float,
    is_prograde: bool
) -> float:
    """Calculates the universal variable of r2 relative r1.

    The universal variable `z = (1 / a) * chi^2`, where `a` is the
    semi-major axis and `chi` is the universal variable.

    Args:
        r1 (np.ndarray): Starting position vector
        r2 (np.ndarray): Findal position vector
        dt (float): Time of flight between r1 and r2
        mu (float): Gravitational parameter of the primary body
        is_prograde (bool): True if the orbit is prograde, False if retrograde

    Returns:
        float: The universal variable.
    """
    r1_mag = np.linalg.norm(r1)
    r2_mag = np.linalg.norm(r2)

    # -------------------- Find the change in true anomaly from r1 to r2
    norm_vec = np.cross(r1, r2)     # Vector normal to the orbital plane

    # TODO: Equation (5.26) Hint: be careful of radians
    if (is_prograde and norm_vec[2] >= 0) or (not is_prograde and norm_vec[2] < 0):
        delta_theta = np.arccos(np.dot(r1, r2) / (r1_mag * r2_mag))
    else:
        delta_theta = 2 * np.pi - np.arccos(np.dot(r1, r2) / (r1_mag * r2_mag))
    

    # -------------------- Compute the Universal Anomaly
    A = np.sin(delta_theta) * np.sqrt((r1_mag * r2_mag)/(1 - np.cos(delta_theta)))     # TODO: Equation (5.35)

    # Note: The following three functions are called inner (or nested) functions
    def y_func(z: float) -> float:
        Sz = stumpff_S(z)
        Cz = stumpff_C(z)
        
        # Add safety check for Cz
        if abs(Cz) < 1e-12:
            return float('inf')
            
        y_val = r1_mag + r2_mag + A * (z * Sz - 1) / np.sqrt(Cz)
        return y_val

    def F(z: float) -> float:
        Sz = stumpff_S(z)
        Cz = stumpff_C(z)
        y = y_func(z)
        
        # Safety checks
        if y <= 0 or abs(Cz) < 1e-6:
            return float('inf')
            
        try:
            term1 = (y / Cz)**(3/2) * Sz
            term2 = A * np.sqrt(y)
            term3 = np.sqrt(mu) * dt
            return term1 + term2 - term3
        except (ValueError, OverflowError):
            return float('inf')
    
    def dFdz(z: float) -> float:
        # Derivative of F(z) w.r.t to z
        # Hint: The variables `A` and `dt` are already defined
        Sz = stumpff_S(z)
        Cz = stumpff_C(z)
        y = y_func(z)

        if abs(z) < 1e-6:
            return (np.sqrt(2) / 40) * (y**(3/2)) + (A / 8) * ( np.sqrt(y) + A * np.sqrt(1 / (2 * y)) )
        else:
            # More explicit safer implementation (expanded)
            termA = (y / Cz)**(3/2) * (  (1/(2*z)) * (Cz - (3/2)*(Sz/Cz))  + (3/4) * (Sz**2 / Cz) )
            termB = (A / 8) * ( 3 * (Sz / Cz) * np.sqrt(y) + A * np.sqrt(Cz / y) )
            return termA + termB
    

    # TODO: Perform Newton's method to find z
    z = 0               # Initial guess for the universal variable
    tolerance = 1e-4
    update = 1

    while abs(update) > tolerance:
        F_val = F(z)
        dfdz_val = dFdz(z)
        update = F_val/dfdz_val    # TODO
        z = z - update
        
        # Check for problematic derivatives
        if abs(dfdz_val) < 1e-6:
            print(f"Warning: Small derivative at z = {z}")
            z = z + 1e-3  # Small perturbation to escape
            break
        
        # Limit the step size to prevent wild oscillations
        if abs(update) > 10:
            update = 10 * np.sign(update)
    
    return z

def universal_anomaly(
    r0: np.ndarray,
    v0: np.ndarray,
    dt: float,
    mu: float,
    tol: float = 1e-8,
    max_iter: float = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculates the universal anomaly after a change in time
    from the position and velocity vectors

    Args:
        r0 (np.ndarray): Initial position vector
        v0 (np.ndarray): Initial velocity vector
        dt (float): Change in time (seconds)
        mu (float): Gravitational constant

    Returns:
        tuple: lagragian coefficients f,g based on universal anomaly
    """
    r0_mag = np.linalg.norm(r0)
    v0_mag = np.linalg.norm(v0)
    vr0 = np.linalg.norm(np.dot(v0, r0)/(r0_mag))                       # Radial velocity
    
    alpha = 2/r0_mag - v0_mag**2/mu   # reciprocal of a
    chi = np.sqrt(mu) * dt * abs(alpha) 


    for _ in range(max_iter):  # Newton’s method
        z = alpha * chi**2
        C = stumpff_C(z)
        S = stumpff_S(z)

        # Universal Kepler equation (Curtis Eq. 3.49)
        F = (r0_mag*vr0/np.sqrt(mu))*chi**2*C + (1-alpha*r0_mag)*chi**3*S + r0_mag*chi - np.sqrt(mu)*dt
        dF = (r0_mag*vr0/np.sqrt(mu))*chi*(1 - z*S) + (1-alpha*r0_mag)*chi**2*C + r0_mag

        delta = F/dF
        chi = chi -  delta
        if abs(delta) < tol:
            break

    # Once converged, compute f, g, fdot, gdot
    z = alpha * chi**2
    C = stumpff_C(z)
    S = stumpff_S(z)

    f = 1 - (chi**2 / r0_mag) * C
    g = dt - (1/np.sqrt(mu)) * chi**3 * S

    return f, g