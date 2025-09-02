import spacetools.constants as sc
import datetime as dt
import numpy as np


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

def sidereal_time(jd, year, month, day, hour=0, minute=0, second=0, east_longitude=0):
    jd0 = utc_to_jd(year, month, day)  # JD at 0h UT
    
    T0 = (jd0 - 2451545.0) / 36525.0
    
    theta_g0 = 100.4606184 + 36000.77004 * T0 \
               + 0.000387933 * T0**2 - (2.583e-8) * T0**3
    
    ut_hours = hour + minute / 60 + second / 3600
    theta_g = theta_g0 + 360.98564724 * (ut_hours / 24.0)
    
    # Local sidereal time
    sidereal_local = (theta_g + east_longitude) % 360.0

    print(f"GST: {theta_g % 360.0} degrees")
    print(f"LST: {sidereal_local} degrees")
    return sidereal_local, theta_g % 360.0 

def r3_rot_matrix(theta_rad):
    c = np.cos(theta_rad)
    s = np.sin(theta_rad)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]])


def ecef_to_enu(ecef: np.ndarray, gst_deg : float,  lat: float, lon: float) -> np.ndarray:
    """
    Convert ECEF coordinates to ENU coordinates.
    """
    
    # Convert ECEF to ECI frame
    R3 = r3_rot_matrix(np.radians(gst_deg))
    eci = R3 @ ecef
    
    # Convert ECI to ENU frame
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)   
    R = np.array([
        [-np.sin(lon_rad), np.cos(lon_rad), 0],
        [-np.sin(lat_rad) * np.cos(lon_rad), -np.sin(lat_rad) * np.sin(lon_rad), np.cos(lat_rad)],
        [np.cos(lat_rad) * np.cos(lon_rad), np.cos(lat_rad) * np.sin(lon_rad), np.sin(lat_rad)]
    ])

    enu = R @ eci
    
    print(f"ENU Coordinates: {enu}")
    return enu

def enu_to_ned(enu: np.ndarray) -> np.ndarray:
    """
    Convert ENU coordinates to NED coordinates.
    ENU: [East, North, Up]
    NED: [North, East, Down]
    """
    R = np.array([
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, -1]
    ])
    ned = R @ enu
    print(f"NED Coordinates: {ned}")
    return ned

import numpy as np

def azimuth_elevation(enu: np.ndarray) -> tuple:
    """
    Compute azimuth and elevation from an ENU vector.
    Input ENU is [E, N, U] (units can be km, m, etc).
    Returns (azimuth_degrees, elevation_degrees) where:
      - azimuth is measured from North toward East, in [0, 360)
      - elevation in degrees in [-90, +90]
    """
    E, N, U = enu/np.linalg.norm(enu)
    slant_range = np.linalg.norm(enu)

    azimuth =np.arcsin(U) 
    elevation = np.arcsin(E / np.cos(azimuth))
    
    print(f"Azimuth: {np.degrees(azimuth)} degrees, Elevation: {np.degrees(elevation)} degrees")
    return azimuth, elevation


latitude = 34.05
longitude = -118.25
r_ecef = np.array([-2562, 4782, 3550])  # Example ECEF coordinates

jd = utc_to_jd(2025, 4, 15, 22, 30, 0)

sid_time, gst_deg = sidereal_time(jd, 2025, 4, 15, 22, 30, 0, 360 - abs(longitude))

enu = ecef_to_enu(r_ecef, gst_deg, latitude, longitude)  # ECEF to ENU conversion

ned = enu_to_ned(enu)  # ENU to NED conversion

azimuth, elevation = azimuth_elevation(enu)  # Azimuth and elevation calculation