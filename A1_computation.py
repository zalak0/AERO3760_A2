"""
A1_computation: Long calculations such as simulations, combining formulae to get a desired result,
                or generating randomised vectors (such as for Question 2)
"""

from scipy.integrate import solve_ivp  # use scipy directly
from matplotlib import pyplot as plt
import numpy as np
import math as m
import random
import spacetools.constants as const

import A1_computation as comp
import A1_vec_transforms as vt


# Two-body dynamics
def two_body(t, y, mu):
    """ Two-body dynamics for satellite orbit
    
    Args:
        t
    
    """
    r = y[:3]
    v = y[3:]
    r_norm = np.linalg.norm(r)
    a = -mu * r / r_norm**3
    return np.concatenate([v, a])

# Propagate orbit in the Perifocal frame
def sim_orbit(state0 : tuple[np.ndarray, np.ndarray], 
              orb_period: float,
              mu: float) -> tuple:
    """Simulating satellite orbit given radial and velocity vectors at 
    a given point in time

    Args:
        state0 (tuple[np.ndarray, np.ndarray]): position and velocity vectors respectively
        orb_period (float): Orbital period of satellite
        mu (float): Gravitational constant

    Returns:
        tuple: x,y,z ECI arrays + time evaluation array
    """    
    t_span = (0, orb_period)
    t_eval = np.linspace(0, orb_period, 3600*3)

    sol = solve_ivp(two_body, t_span, state0, args=(mu,), t_eval=t_eval, rtol=1e-9, atol=1e-12)
    print("Orbit simulated!\n")
    
    rx, ry, rz = sol.y[0], sol.y[1], sol.y[2]
    return rx, ry, rz, t_eval

# Compute range, azimuth, elevation from ECI coordinates
def compute_range_az_el(rx_eci : np.ndarray, ry_eci :np.ndarray, rz_eci :np.ndarray, 
                        times_s : np.ndarray, gs_lat_deg : float, gs_lon_deg : float, 
                        gs_h_km: float =0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized pipeline: ECI state -> (range, az, el) over a ground station.

    Args:
        rx_eci (np.ndarray): position of Satellite in X-axis in ECI frame (km)
        ry_eci (np.ndarray): position of Satellite in Y-axis in ECI frame (km)
        rz_eci (np.ndarray): position of Satellite in Z-axis in ECI frame (km)
        times_s (np.ndarray): Corresponding time stamps (seconds)
        gs_lat_deg (float): latitude of ground-station (degrees)
        gs_lon_deg (float): longitude of ground station (degrees)
        gs_h_km (float, optional): Ground station height above sea-level (km). Defaults to 0.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        site of ground station in ECEF frame + range + azimuth + elevation arrays
    """ 
    
    lat_rad = np.radians(gs_lat_deg)
    lon_rad = np.radians(gs_lon_deg)
    r_site_ecef = vt.geodetic_to_ecef(lat_rad, lon_rad, gs_h_km)
    print(f"GS ECEF (km): {r_site_ecef}")

    az_list, el_list, rng_list = [], [], []

    for x, y, z, t in zip(rx_eci, ry_eci, rz_eci, times_s):
        # Convert ECI to ECEF using the time-dependent rotation
        r_ecef = vt.eci_to_ecef(np.array([x, y, z]), const.ROT_V_EARTH, t)
        
        # Convert ECEF to ENU 
        enu = vt.ecef_to_enu(r_ecef, r_site_ecef, lat_rad, lon_rad)
        
        # Convert ENU to range, azimuth, elevation
        rng, az, el = vt.enu_to_range_azel(enu)
        rng_list.append(rng)
        az_list.append(az)
        el_list.append(el)

    return r_site_ecef, np.array(rng_list), np.array(az_list), np.array(el_list)

def coverage_analysis(times_s : np.ndarray, visible_mask : np.ndarray[bool], min_elevation_deg=20.0):
    """Analyzes coverage based on elevation data and time stamps.

    Args:
        times_s (np.ndarray): Corresponding time stamps (seconds).
        visible_mask (np.ndarray[bool]): boolean array that determines when current elevation > minimum eleveation
        min_elevation_deg (float, optional): Minimum elevation angle for visibility (degrees). Defaults to 20.0.

    Returns:
        tuple: Total visible time in seconds, number of passes, list of pass start indices, list of pass end indices
    """
        
    # Find pass boundaries (where visibility changes)
    visibility_changes = np.diff(visible_mask.astype(int)) # 1 where visibility starts, -1 where it ends
    pass_starts = np.where(visibility_changes == 1)[0] + 1 # +1 to correct index shift from diff
    pass_ends = np.where(visibility_changes == -1)[0] + 1 # +1 to correct index shift from diff
    
    # Deduce satellite visibility starts or ends at the array boundaries
    if visible_mask[0]:
        pass_starts = np.insert(pass_starts, 0, 0)  # Visible from start
    if visible_mask[-1]:
        pass_ends = np.append(pass_ends, len(visible_mask)) # Visible until end
    
    # Calculate coverage statistics
    dt = times_s[1] - times_s[0]  # Time step
    total_visible_time = np.sum(visible_mask) * dt
    total_simulation_time = times_s[-1] - times_s[0] # Total time
    coverage_percentage = 100 * total_visible_time / total_simulation_time
    
    print(f"\nCoverage Analysis (min elevation: {min_elevation_deg}°)")
    print(f"Total coverage time: {total_visible_time/3600:.2f} hours")
    print(f"Number of passes: {len(pass_starts)}")
    print(f"Coverage percentage: {coverage_percentage:.2f}%")
    
    return pass_starts, pass_ends, total_visible_time, coverage_percentage, total_simulation_time

def random_state_vector(rx_eci : np.ndarray, ry_eci : np.ndarray, rz_eci : np.ndarray, 
                        visible_mask : np.ndarray[bool], t_eval : np.ndarray, gs_lon_deg : float, gs_lat_deg : float, 
                        gs_h_km: float=0.0):
    """ Selects realistic position vectors for Gibbs, Lambert, and Gauss OD methods
    based on typical ground station tracking scenarios.

    Args:
        rx_eci (np.ndarray): position of Satellite in X-axis in ECI frame (km)
        ry_eci (np.ndarray): position of Satellite in Y-axis in ECI frame (km)
        rz_eci (np.ndarray): position of Satellite in Z-axis in ECI frame (km) 
        visible_mask (np.ndarray[bool]): visible_mask (np.ndarray[bool]): boolean array that determines 
                                        when current elevation > minimum elevation
        t_eval (np.ndarray): Corresponding time stamps (seconds)
        gs_lat_deg (float): latitude of ground-station (degrees)
        gs_lon_deg (float): longitude of ground station (degrees)
        gs_h_km (float, optional): Ground station height above sea-level (km). Defaults to 0.
    """    
    lat_rad = np.radians(gs_lat_deg)
    long_rad = np.radians(gs_lon_deg)
    
    # Stack into (N, 3) position matrix
    r_vectors = np.vstack((rx_eci, ry_eci, rz_eci)).T  # shape (N, 3)
    total_points = len(r_vectors)
    
    # Coverage analysis to find passes
    pass_starts, pass_ends, _, _, _ = comp.coverage_analysis(t_eval, visible_mask)
    
    
    # Select a random pass and random indices within that pass
    # This is to emulate realistic tracking scenarios, where observations are made during visible passes 
    # across relatively short time spans
    pass_num = random.randint(2, len(pass_starts) - 1)
    gibbs_idx = random.choices(range(pass_starts[pass_num - 1], pass_ends[pass_num - 1]), k=3)
    gibbs_idx.sort()
    
   # Pre-allocate 3x3 array for 3 observation points
    gs_eci_array = np.zeros((3, 3))
    
    # Calculate ground station position in ECEF
    gs_ecef = vt.geodetic_to_ecef(lat_rad, long_rad, gs_h_km)

    # Check angular separation
    gibbs_vecs = r_vectors[gibbs_idx]

    # ---- Lambert Method ----
    # Choose two points from the same pass, but spaced apart by 10-60 minutes
    lambert_vecs = r_vectors[gibbs_idx[:2]]
    lambert_dt = abs(t_eval[gibbs_idx[1]] - t_eval[gibbs_idx[0]])
    
    # ---- Gauss Method ----
    # For Gauss: Use the same 3 points as Gibbs but convert to line-of-sight
    gauss_vecs = r_vectors[gibbs_idx]
    gs_eci_array = np.zeros((3, 3))
    
    for i, idx in enumerate(gibbs_idx):
        actual_time = t_eval[idx]
        gs_eci_array[i] = vt.eci_to_ecef(gs_ecef, const.ROT_V_EARTH, actual_time, reverse=True)
    
    los_vecs = gauss_vecs - gs_eci_array # vector from GS to satellite
    los_unit = los_vecs / np.linalg.norm(los_vecs, axis=1)[:, None]
    
    print(f"Gauss vecs: {gauss_vecs}")
    print(f"gs_eci: {gs_eci_array}")

    norms = np.linalg.norm(los_vecs, axis=1)
    angles = [np.arccos(np.dot(los_vecs[i], los_vecs[j])/(norms[i]*norms[j]))
              for i in range(3) for j in range(i+1,3)]
    
    print(f"angles: {angles}")
    
    # If angles too small (<5 deg), warn
    if any(np.degrees(ang) < 5 for ang in angles):
        print("Warning: LOS vectors nearly coplanar — Gauss may fail!")
        exit(0)
    
    print(f"\nSelected Indices for OD Methods: {gibbs_idx}"
          f"\nGibbs Vectors (km): {gibbs_vecs}"
          f"\nLambert Vectors (km): {lambert_vecs}, Δt = {lambert_dt:.1f} s"
          f"\nGauss LOS Unit Vectors: {los_unit}")
    
    return gibbs_vecs, lambert_vecs, lambert_dt, los_unit, gibbs_idx

def orbital_elements_from_state(r_vec, v_vec, mu):
    """Calculates the orbital elements from the state vectors.

    Args:
        r_vec (np.ndarray): Position vector in km
        v_vec (np.ndarray): Velocity vector in km/s
        mu (float): Gravitational parameter of the central body in km^3/s^2

    Returns:
        tuple: Semi-major axis (a), eccentricity (e), inclination (i), RAAN, argument of perigee (arg_per), true anomaly (f)
    """
    r = np.linalg.norm(r_vec)
    v = np.linalg.norm(v_vec)
    
    v_r = np.dot(r_vec, v_vec) / r  # Radial velocity
    
    # Specific angular momentum
    h_vec = np.cross(r_vec, v_vec)
    h = np.linalg.norm(h_vec)
    
    # Inclination
    i = np.arccos(h_vec[2] / h)
    
    # Node vector
    K = np.array([0, 0, 1])
    N_vec = np.cross(K, h_vec)
    N = np.linalg.norm(N_vec)
    
    # RAAN (using arctan2 for correct quadrant)
    RAAN = 0
    if N >= 0:
        RAAN = np.arctan2(N_vec[1], N_vec[0]) % (2 * np.pi)
    else:
        RAAN = 0
        
    # Eccentricity vector
    e_vec = (1/mu) * (np.cross(v_vec, h_vec) - mu * (r_vec / r))
    e = np.linalg.norm(e_vec)
    
    # Semi-major axis
    a = 1 / ((2/r) - (v**2/mu))
    
    # True anomaly
    true_anomaly = 0
    if v_r >= 0:
        f = np.arccos(np.dot(e_vec, r_vec) / (e * r ))
    else:
        f = 2 * np.pi - np.arccos(np.dot(e_vec, r_vec) / (e * r ))
    
    print(f"\nOrbital Elements:\n \
            Semi-major axis (a): {a:.3f} km\n \
            Eccentricity (e): {e:.6f}\n \
            Inclination (i): {np.degrees(i):.3f}°\n \
            RAAN: {np.degrees(RAAN):.3f}°\n \
            True Anomaly: {np.degrees(f):.3f}°")


