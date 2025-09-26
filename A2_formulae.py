import numpy as np
import spacetools.constants as const

def mean_to_true_anomaly(mean_anomaly : float, eccentricity : float):
    print(mean_anomaly)
    print(eccentricity)
    
    # Convert mean anomaly to eccentric anomaly using iterative method
    E = mean_anomaly - eccentricity/2  # Initial guess
    tolerance = 1e-6
    while True:
        f = E - eccentricity * np.sin(E) - mean_anomaly
        f_dash = 1 - eccentricity * np.cos(E)
        delta = f / f_dash
        E -= delta
        if abs(delta) < tolerance:
            break

    # Convert eccentric anomaly to true anomaly
    true_anomaly = 2 * np.arctan2(np.sqrt(1 + eccentricity) *
                                    np.sin(E / 2), np.sqrt(1 - eccentricity) * np.cos(E / 2))

    return true_anomaly

def calculate_orbital_parameters(eccentricity : float, mean_motion : float, mu : float,
                                 earth_rad : float) -> tuple[float] :
    """Calculates more extensive orbital parameters of a satellite
    Args:
        eccentricity (float)
        mean_motion (float): Revolutions per day
        mu (float): Gravitational constant

    Returns:
        tuple[float]: period and semi-major axis
    """
    # Convert mean motion from revs/day to seconds/rev
    period = (1/mean_motion)* 24 * 3600

    # Calculate semi-major axis (a) using Kepler's third law
    semimajor_axis = (period * np.sqrt(mu)/(2 * np.pi)) ** (2/3)

    # Calculate perigee and apogee distances
    r_perigee = semimajor_axis * (1 - eccentricity)
    alt_perigee = r_perigee - earth_rad
    r_apogee = semimajor_axis * (1 + eccentricity)
    alt_apogee = r_apogee - earth_rad

    # Calculate angular momentum (h)
    angular_momentum = np.sqrt(semimajor_axis * mu * (1 - eccentricity**2))

    print("\033[4m" + "Orbital properties:" + "\033[0m")
    print(f"Perigee altitude (km):             {alt_perigee:.3f}")
    print(f"Apogee altitude (km):              {alt_apogee:.3f}")
    print(f"Semi-major axis (km):              {semimajor_axis:.3f} ")
    print(f"Orbital period (s):                {period:.3f} ")
    print(f"Angular momentum (km^2/s):         {angular_momentum:.3f}", end="\n\n")

    return period, semimajor_axis

def utc_to_jd(year : int, month : int, day : int, 
              hour: int =0, minute: int =0, second: int =0) -> float:
    """
    Convert UTC date and time to Julian Date.   
    """

    j0 = 367 * year - np.floor((7 * (year + np.floor((month + 9) / 12))) / 4) \
        + np.floor((275 * month) / 9) + day + 1721013.5
    j1 = (hour + minute / 60 + second / 3600) / 24
    jd = j0 + j1
    
    print(f"Julian date: {jd}")
    return jd

def propagate_mean_anomaly(M0: float, n: float, dt_days: float):
    """Propagate mean anomaly forward in time"""
    # n is in revolutions per day, convert to degrees per day
    n_deg_per_day = n * 360.0
    M = M0 + n_deg_per_day * dt_days
    return M % 360.0  # Keep within 0-360 degrees

def psuedorange(geometric_range : float,
                noise : bool = False,
                clock_bias : float = 50e-9 * const.c/1000,
                Gaussian_noise: float = 2):
    
    if noise:
        psuedorange = geometric_range + clock_bias + np.random.normal(0, Gaussian_noise/1e3)
    else:
        psuedorange = geometric_range + clock_bias
    
    return psuedorange