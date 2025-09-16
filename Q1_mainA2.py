import spacetools
import spacetools.constants as const
import numpy as np
import matplotlib.pyplot as plt

import A2_simulation as sim
import A2_plots as plot

from sgp4.api import Satrec, jday
import numpy as np

import math

def extract_epoch_from_tle(line1: str):
    """Extract epoch from TLE line 1"""
    epoch_str = line1[18:32].strip()
    year_str = epoch_str[:2]
    day_of_year = float(epoch_str[2:])
    
    # Convert 2-digit year to 4-digit (assuming 20xx)
    year = 2000 + int(year_str)
    
    return year, day_of_year

def day_of_year_to_jd(year: int, day_of_year: float):
    """Convert year and day of year to Julian Date"""
    # January 1st Julian Date for given year
    jan1_jd = 367 * year - int(7 * (year + int((0 + 9) / 12)) / 4) + int(275 * 0 / 9) + 1 + 1721013.5
    return jan1_jd + day_of_year - 1

def propagate_mean_anomaly(M0: float, n: float, dt_days: float):
    """Propagate mean anomaly forward in time"""
    # n is in revolutions per day, convert to degrees per day
    n_deg_per_day = n * 360.0
    M = M0 + n_deg_per_day * dt_days
    return M % 360.0  # Keep within 0-360 degrees

def deduce_tle_with_sync(file_name: str, satellites_info: list, reference_year: int = 2025, 
                        reference_month: int = 9, reference_day: int = 14):
    """
    Extract TLE data and synchronize all satellites to reference epoch
    satellites_info: list of (name, line1_index, line2_index) tuples
    """
    
    with open(file_name, 'r', encoding="utf-8") as f:
        lines = f.readlines()
    
    # Calculate reference Julian Date
    ref_jd = day_of_year_to_jd(reference_year, 1) + \
             (reference_month - 1) * 30.44 + reference_day - 1  # Approximate
    
    synchronized_satellites = []
    
    for name, line1_idx, line2_idx in satellites_info:
        line1 = lines[line1_idx].strip()
        line2 = lines[line2_idx].strip()
        line2_split = line2.split()
        
        # Extract orbital parameters
        inclination = float(line2_split[2])
        raan = float(line2_split[3])
        eccentricity = float('0.' + line2_split[4])
        arg_perigee = float(line2_split[5])
        mean_anomaly = float(line2_split[6])
        mean_motion = float(line2_split[7])
        
        # Extract and convert epoch
        sat_year, sat_day_of_year = extract_epoch_from_tle(line1)
        sat_jd = day_of_year_to_jd(sat_year, sat_day_of_year)
        
        # Calculate time difference in days
        dt_days = ref_jd - sat_jd
        
        # Propagate mean anomaly to reference time
        synchronized_mean_anomaly = propagate_mean_anomaly(mean_anomaly, mean_motion, dt_days)
        
        print(f"\033[4mSatellite {name}:\033[0m")
        print(f"Original epoch: Year {sat_year}, Day {sat_day_of_year:.6f}")
        print(f"Time difference: {dt_days:.6f} days")
        print(f"Original Mean Anomaly: {mean_anomaly:.3f}°")
        print(f"Synchronized Mean Anomaly: {synchronized_mean_anomaly:.3f}°")
        print(f"Inclination: {inclination:.4f}°")
        print(f"RAAN: {raan:.4f}°")
        print(f"Eccentricity: {eccentricity:.6f}")
        print()
        
        synchronized_satellites.append({
            'name': name,
            'inclination': inclination,
            'raan': raan,
            'eccentricity': eccentricity,
            'arg_perigee': arg_perigee,
            'mean_anomaly': synchronized_mean_anomaly,
            'mean_motion': mean_motion,
            'epoch_jd': ref_jd
        })
    
    return synchronized_satellites

def question_1():
    mu = const.MU_EARTH/1e9 #In km^3/s^2
    earth_rad = const.R_EARTH/1e3 # In km
    omega_e = const.ROT_V_EARTH
    
    TLE_file = "Galileo_TLE.txt"
    
    # Define satellite positions in your file (assuming 3-line format)
    satellites_info = [
        ("GSAT0201 (GALILEO 5)", 1, 2),
        ("GSAT0202 (GALILEO 6)", 4, 5),
        ("GSAT0203 (GALILEO 7)", 7, 8),
        ("GSAT0203 (GALILEO 8)", 10, 11),
        ("GSAT0203 (GALILEO 9)", 13, 14),
        ("GSAT0203 (GALILEO 10)", 16, 17),
        ("GSAT0203 (GALILEO 11)", 19, 20),
        ("GSAT0203 (GALILEO 12)", 22, 23),
    ]
    
    synced_sats = deduce_tle_with_sync(TLE_file, satellites_info, 2025, 9, 14)
    
    # Simulate ground-track for 24 hours
    time_sim = 24 * 3600
    points_sim = time_sim/(5 * 60)     # Time of simulation/increment for amount of points to simulate

    # Simulate ground-tracks for ideal and j2 and output tuples of arrays
    Gals_gt, Gals_eci = sim.sim_ground_track_reformatted(synced_sats, len(satellites_info), time_sim, points_sim)

    fig = plt.figure()
    ax = plt.axes(projection='3d')
    # Orbit in ECI frame
    plot.plot_eci(fig, ax, Gal_5_eci, earth_rad, "Galileo 5")
    plot.plot_eci(fig, ax, Gal_6_eci, earth_rad, "Galileo 6")
    plot.plot_eci(fig, ax, Gal_7_eci, earth_rad, "Galileo 7")
    plot.plot_eci(fig, ax, Gal_8_eci, earth_rad, "Galileo 8")
    plot.plot_eci(fig, ax, Gal_9_eci, earth_rad, "Galileo 9")
    plot.plot_eci(fig, ax, Gal_10_eci, earth_rad, "Galileo 10")
    plot.plot_eci(fig, ax, Gal_11_eci, earth_rad, "Galileo 11")
    plot.plot_eci(fig, ax, Gal_12_eci, earth_rad, "Galileo 12", show = True)

    plot.plot_ground_track(Gal_5_gt)  

if __name__ == "__main__":
    question_1()