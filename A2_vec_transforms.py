"""
A1_vec_transforms: Includes all frame transformations

"""

import numpy as np
import spacetools.constants as const

def perifocal_to_eci(x_p: np.ndarray, i : float, raan : float, omega : float) -> np.ndarray:
    """Transforms a vector from the perifocal frame to the a
    centred inertial frame

    Args:
        x_p (np.ndarray): A vector in the perifocal frame
        i (float): inclination angle (radians)
        raan (float): right angle of ascending node (radians)
        omega (float): argument of perigee (radians)
    Returns:
        np.ndarray: A vector in the ECI frame
    """

    # Constructing the perifocal to ECI direction cosine matrix
    # First row
    m11 = -np.sin(raan)*np.cos(i)*np.sin(omega) + np.cos(raan)*np.cos(omega)
    m12 = -np.sin(raan)*np.cos(i)*np.cos(omega) - np.cos(raan)*np.sin(omega)
    m13 = np.sin(raan)*np.sin(i)

    # Second row
    m21 = np.cos(raan)*np.cos(i)*np.sin(omega) + np.sin(raan)*np.cos(omega)
    m22 = np.cos(raan)*np.cos(i)*np.cos(omega) - np.sin(raan)*np.sin(omega)
    m23 = -np.cos(raan)*np.sin(i)

    # Third row
    m31 = np.sin(i)*np.sin(omega)
    m32 = np.sin(i)*np.cos(omega)
    m33 = np.cos(i)

    q = np.array([
        [m11, m12, m13],
        [m21, m22, m23],
        [m31, m32, m33]
    ], dtype=np.float64)

    # Apply the transformation (Equation 3)
    x_eci = q @ x_p
    return x_eci


def eci_to_lla(r_eci : tuple[float], omega_e : float, dt : float) -> tuple[float, float]:
    """Function for algorithm 4.1, converts to ECI vector to ECEF and hence find
    the longitude and latitude coordinates of the satellite at that specific point

    Args:
        r_eci (tuple[float]): Radius vector in ECI frame
        omega_e (float): Rotational constant of Earth (rad/s)
        dt (float): Time since beginning of simulation

    Returns:
        tuple[float, float]: _description_
    """
    # Convert ECI radius vector to ECEF radius vector
    r_ecef = eci_to_ecef(r_eci, omega_e, dt)

    # Extract components from ECEF vector
    x_ecef = r_ecef[0]
    y_ecef = r_ecef[1]
    z_ecef = r_ecef[2]
    r_ecef_mag = np.linalg.norm(r_ecef)

    # Calculate unit vector components to apply algorithm 4.1
    l = x_ecef / r_ecef_mag
    m = y_ecef / r_ecef_mag
    n = z_ecef / r_ecef_mag

    # Declination angle (analogous to latitude)
    dec_ang = np.degrees(np.arcsin(n))

    # Right ascension (like celestial longitude) (-180 to 180 degree range)
    if m > 0:
        alpha = np.degrees(np.arccos(l / np.cos(np.radians(dec_ang))))
    else:
        alpha = -np.degrees(np.arccos(l / np.cos(np.radians(dec_ang))))

    return alpha, dec_ang

def geodetic_to_ecef(lat_rad, lon_rad, gs_h_km=0.0):
    """Convert geodetic ground station coordinates (rad, rad, km) to ECEF (km) for circular Orbits
    
    Args:
        altitude (float): Altitude above sea level in km
        lat_rad (float): Latitude in radians
        lon_rad (float): Longitude in radians
        h_km (float, optional): Height above sea_level in km. Defaults to 0.0.
    """
        
    N = const.R_EARTH/1000
    x = (N + gs_h_km) * np.cos(lat_rad) * np.cos(lon_rad)
    y = (N + gs_h_km) * np.cos(lat_rad) * np.sin(lon_rad)
    z = (N + gs_h_km) * np.sin(lat_rad)
    return np.array([x, y, z])

def eci_to_ecef(
    vector: np.ndarray,
    omega_e : float,
    delta_t : float,
    reverse = False,
) -> np.ndarray:
    """Converts a vector in ECI frame to ECEF using a rotational matrix

    Args:
        vector (tuple[float]): Initial ECI vector
        omega_e (float): Rotational constant of earth (rad/s)
        delta_t (float): Time since beginning of simulation

    Returns:
        np.ndarray: returns ECEF vector/array
    """
    # Compute Earth's rotation angle (in radians)
    theta_earth = omega_e * delta_t

    rot_matrix = np.array([
        [ np.cos(theta_earth), -np.sin(theta_earth), 0],
        [ np.sin(theta_earth),  np.cos(theta_earth), 0],
        [ 0,                   0,                   1]
    ])
    
    if reverse:
        rot_matrix =  np.linalg.inv(rot_matrix)  # Invert for reverse transformation

    vec_new = rot_matrix @ vector
    return vec_new

def r3_rot_matrix(theta_rad):
    c = np.cos(theta_rad)
    s = np.sin(theta_rad)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]])

def elements_to_perifocal(a : float, e : float, theta : float, mu: float) -> tuple[np.ndarray]:
    """Converts a set of orbital elements to the position and
    velocity vectors in the perifocal frame.

    Args:
        h (float): angular momentum
        e (float): eccentricity
        theta (float): true anomaly (radians)
        mu (float): gravitational parameter of the central body

    Returns:
        tuple[np.ndarray]: position and velocity vectors in the perifocal frame
    """
    h = np.sqrt(mu * a * (1 - e**2))
    # Position vector in the perifocal frame
    r_p = (h**2/mu * 1/(1 + e * np.cos(theta))) * \
            np.array([np.cos(theta), np.sin(theta), 0],
                    dtype = np.float64)
    v_p = mu/h * np.array([-np.sin(theta), e + np.cos(theta), 0],
                    dtype = np.float64)
    return r_p, v_p

def eci_to_ecef(
    vector: np.ndarray,
    omega_e : float,
    delta_t : float,
    reverse = False,
) -> np.ndarray:
    """Converts a vector in ECI frame to ECEF using a rotational matrix

    Args:
        vector (tuple[float]): Initial ECI vector
        omega_e (float): Rotational constant of earth (rad/s)
        delta_t (float): Time since beginning of simulation

    Returns:
        np.ndarray: returns ECEF vector/array
    """
    # Compute Earth's rotation angle (in radians)
    theta_earth = omega_e * delta_t

    rot_matrix = np.array([
        [ np.cos(theta_earth), -np.sin(theta_earth), 0],
        [ np.sin(theta_earth),  np.cos(theta_earth), 0],
        [ 0,                   0,                   1]
    ])
    
    if reverse:
        rot_matrix =  np.linalg.inv(rot_matrix)  # Invert for reverse transformation

    vec_new = rot_matrix @ vector
    return vec_new

def ecef_to_enu(r_ecef: np.ndarray, r_site_ecef: np.ndarray, 
                lat_rad: float, lon_rad: float, reverse: bool = False) -> np.ndarray:
    """
    Convert ECEF coordinates to ENU coordinates.
    
    Args:
        r_ecef: Satellite position in ECEF frame
        r_site_ecef: Ground station position in ECEF frame  
        lat_rad: Ground station latitude in radians
        lon_rad: Ground station longitude in radians
    
    Returns:
        enu: Position vector in ENU frame [East, North, Up]
    """
    
    # Vector from ground station to satellite in ECEF
    ecef_relative = r_ecef - r_site_ecef
    
    # Transformation matrix from ECEF to ENU
    sin_lat = np.sin(lat_rad)
    cos_lat = np.cos(lat_rad)
    sin_lon = np.sin(lon_rad)
    cos_lon = np.cos(lon_rad)
    
    # ENU transformation matrix
    R_ecef_to_enu = np.array([
        [-sin_lon, cos_lon, 0],
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat]
    ])
    
    if reverse:
        R_ecef_to_enu = np.linalg.inv(R_ecef_to_enu)
    
    enu = R_ecef_to_enu @ ecef_relative

    return enu

def enu_to_range_azel(enu: np.ndarray) -> tuple:
    """ 
    Compute range, azimuth and elevation from an ENU vector.
    Input ENU is [E, N, U] (units can be km, m, etc).

    Args:
        enu (np.ndarray): satellite position in topcentric frame using 
                          ENU coordinate system

    Returns:
        tuple: (slant_range, azimuth_rad, elevation_rad) where:
      - azimuth is measured from North toward East, in [0, 2π)
      - elevation in radians in [-π/2, +π/2]
    """    
    E, N, U = enu[0], enu[1], enu[2]
    slant_range = np.linalg.norm(enu)
    
    # Elevation angle (angle above horizontal plane)
    elevation = np.arctan2(U, np.sqrt(E**2 + N**2))
    
    # Azimuth angle (from North toward East)
    azimuth = np.arctan2(E, N)
    
    # Ensure azimuth is in [0, 2π)
    if azimuth < 0:
        azimuth += 2 * np.pi

    return slant_range, azimuth, elevation