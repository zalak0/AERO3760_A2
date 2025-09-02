import math as m
import numpy as np

def find_angular_momentum(semimajor_axis : float, eccentricity : float, mu : float) -> float:
    """Calculates angular momentum using semi-major axis and eccentricity

    Args:
        semimajor_axis (float): Semi-major axis of satellite (km)
        eccentricity (float): Eccentricity of the orbit 
        mu (float): Gravitational constant

    Returns:
        float: Angular momentum
    """    
    h = m.sqrt(mu * semimajor_axis * (1 - eccentricity**2))
    return h

def find_orbital_period(semimajor_axis: float, mu: float) -> float:
    """Calculates the period of a Keplerian orbit.

    Args:
        semimajor_axis (float)
        mu (float): Gravitational parameter

    Returns:
        float: The orbital period in seconds
    """
    period = ((2*m.pi)/m.sqrt(mu)) * (semimajor_axis)**(3/2)
    return period

def radius_to_ta(
    distance: float,
    angular_momentum: float,
    eccentricity: float,
    mu: float
) -> tuple[float]:
    """_summary_

    Args:
        distance (float): primary focus
        angular_momentum (float): h
        eccentricity (float): e
        mu (float): Gravitational constant

    Returns:
        tuple[float]: Two possible answers of true anomaly in radians
    """
    true_anomaly1 = m.acos(((angular_momentum**2/(mu * distance)) - 1)/eccentricity)
    true_anomaly2 = 2 * m.pi - true_anomaly1
    return true_anomaly1, true_anomaly2

def radial_vector(
    semi_major_axis: float,
    eccentricity: float,
    true_anomaly: float,
    mu: float
) -> float:
    """Calculates the radial distance of a satellite from the central body

    Args:
        semi_major_axis (float): semi-major axis
        eccentricity (float): eccentricity
        true_anomaly (float): true anomaly in radians
        mu (float): Gravitational constant

    Returns:
        float: radial distance in km
    """
    r_mag = (semi_major_axis * (1 - eccentricity**2)) / (1 + eccentricity * m.cos(true_anomaly))
    r_vec = r_mag * np.array([m.cos(true_anomaly), m.sin(true_anomaly), 0])
    print(r_vec)
    return r_vec

def velocity_vector(
    eccentricity: float,
    angular_momentum: float,
    true_anomaly: float,
    mu: float
) -> float:
    """Calculates the velocity vector of a satellite in orbit

    Args:
        semi_major_axis (float): semi-major axis
        eccentricity (float): eccentricity
        true_anomaly (float): true anomaly in radians
        mu (float): Gravitational constant

    Returns:
        float: velocity vector in km/s
    """
    v_mag = mu/angular_momentum
    v_vec = v_mag * np.array([-m.sin(true_anomaly), eccentricity + m.cos(true_anomaly), 0])
    
    print(v_vec)
    return v_vec

def stumpff_S(z: float) -> float:
    """Calculates the Stumpff function S(z)

    Args:
        z (float): constant based on Universal anomaly and semi-major axis

    Returns:
        function output
    """
    if z > 0:
        sz = (m.sqrt(z) - m.sin(m.sqrt(z)))/(m.sqrt(z)**3)
    elif z < 0:
        sz = (m.sinh(m.sqrt(-z)) - m.sqrt(-z))/(m.sqrt(-z)**3)
    else:
        sz = 1/6
    return sz

def stumpff_C(z: float) -> float:
    """Calculates the Stumpff function C(z)

    Args:
        z (float): constant based on Universal anomaly and semi-major axis

    Returns:
        function output
    """
    if z > 0:
        cz = (1 - m.cos(m.sqrt(z)))/(z)
    elif z < 0:
        cz = (m.cosh(m.sqrt(-z)) - 1)/(-z)
    else:
        cz = 1/2
    return cz
    