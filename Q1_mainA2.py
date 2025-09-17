import spacetools
import spacetools.constants as const
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import random

import A2_simulation as sim
import A2_plots as plot
import A2_TLEs as tle

def position_at_3_times(Gals_longitude, Gals_latitude, 
                        Gals_x_eci, Gals_y_eci, Gals_z_eci,
                        num_sats :float, points_sim : float):

    t1, t2, t3 = random.sample(range(points_sim + 1), 3)
    
    x_eci = np.zeros((num_sats, 3))
    y_eci = np.zeros((num_sats, 3))
    z_eci = np.zeros((num_sats, 3))
    lon = np.zeros((num_sats, 3))
    lat = np.zeros((num_sats, 3))
    
    times = [t1, t2, t3]
    
    for i in range(num_sats):
        for t in range(len(times)):
            x_eci[i][t] = Gals_x_eci[i][times[t]]
            y_eci[i][t] = Gals_y_eci[i][times[t]]
            z_eci[i][t] = Gals_z_eci[i][times[t]]
            lon[i][t] = Gals_longitude[i][times[t]]
            lat[i][t] = Gals_latitude[i][times[t]]

def position_at_3_times(Gals_longitude, Gals_latitude, 
                        Gals_x_eci, Gals_y_eci, Gals_z_eci,
                        num_sats: int, points_sim: int):
    
    # Select 3 random time indices
    t1, t2, t3 = sorted(random.sample(range(points_sim + 1), 3))
    times = [t1, t2, t3]
    time_labels = ['Early', 'Mid', 'Late']
    
    # Initialize arrays
    x_eci = np.zeros((num_sats, 3))
    y_eci = np.zeros((num_sats, 3))
    z_eci = np.zeros((num_sats, 3))
    lon = np.zeros((num_sats, 3))
    lat = np.zeros((num_sats, 3))
    
    # Extract positions at the 3 time epochs
    for i in range(num_sats):
        for t in range(len(times)):
            x_eci[i][t] = Gals_x_eci[i][times[t]]
            y_eci[i][t] = Gals_y_eci[i][times[t]]
            z_eci[i][t] = Gals_z_eci[i][times[t]]
            lon[i][t] = Gals_longitude[i][times[t]]
            lat[i][t] = Gals_latitude[i][times[t]]

    plot.plot_satellites_at_3_times(x_eci, y_eci, z_eci, lat, lon, 
                                    times, time_labels, num_sats)

    # Print selected times for reference
    print(f"Selected time indices: {times}")
    print(f"This represents times: {[t*5 for t in times]} minutes into the simulation")
    
    return x_eci, y_eci, z_eci, lon, lat, times
    
def question_1():
    mu = const.MU_EARTH/1e9 #In km^3/s^2
    earth_rad = const.R_EARTH/1e3 # In km
    omega_e = const.ROT_V_EARTH
    
    TLE_file = "Galileo_TLE.txt"
    
    # Define satellite positions in your file (assuming 3-line format)
    Galileo_extract_info = [
        ("GSAT0201 (GALILEO 5)", 1, 2),
        ("GSAT0202 (GALILEO 6)", 4, 5),
        ("GSAT0203 (GALILEO 7)", 7, 8),
        ("GSAT0203 (GALILEO 8)", 10, 11),
        ("GSAT0203 (GALILEO 9)", 13, 14),
        ("GSAT0203 (GALILEO 10)", 16, 17),
        ("GSAT0203 (GALILEO 11)", 19, 20),
        ("GSAT0203 (GALILEO 12)", 22, 23),
    ]
    num_sats = len(Galileo_extract_info)
    
    # Selecting reference date of 14/09/2025
    Galileo_synced_stats = tle.deduce_tle_with_sync(TLE_file, Galileo_extract_info, 2025, 9, 14)
    
    # Simulate ground-track for 24 hours
    time_sim = 24 * 3600
    points_sim = int(time_sim/(5 * 60))     # Time of simulation/increment for amount of points to simulate

    # Simulate ground-tracks for ideal and j2 and output tuples of arrays
    Gals_longitude, Gals_latitude, Gals_x_eci, Gals_y_eci, Gals_z_eci = \
        sim.sim_orbits_and_gt(Galileo_synced_stats, num_sats, 
                                         time_sim, points_sim, omega_e, mu, earth_rad)

    # Orbit in ECI frame
    plot.plot_eci(Galileo_synced_stats, Gals_x_eci, Gals_y_eci, Gals_z_eci,
                              len(Galileo_extract_info), earth_rad)

    position_at_3_times(Gals_longitude, Gals_latitude, Gals_x_eci, Gals_y_eci, Gals_z_eci,
                        num_sats, points_sim)  

if __name__ == "__main__":
    question_1()