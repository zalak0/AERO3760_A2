import spacetools
import spacetools.constants as const
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import random

import A2_simulation as sim
import A2_plots as plot
import A2_TLEs as tle
import A2_vec_transforms as vt
import A2_computation as comp

def question_1_part1():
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
    Gals_longitude, Gals_latitude, Gals_x_eci, Gals_y_eci, Gals_z_eci, t_eval = \
        sim.sim_orbits_and_gt(Galileo_synced_stats, num_sats, 
                                         time_sim, points_sim, omega_e, mu, earth_rad)

    # Orbit in ECI frame
    plot.plot_eci(Galileo_synced_stats, Gals_x_eci, Gals_y_eci, Gals_z_eci,
                              len(Galileo_extract_info), earth_rad)

    comp.position_at_3_times(Gals_longitude, Gals_latitude, Gals_x_eci, Gals_y_eci, Gals_z_eci,
                        num_sats, points_sim)  
    
    return Gals_x_eci, Gals_y_eci, Gals_z_eci, Galileo_synced_stats, t_eval
    
def question_1_part2(Gals_x_eci, Gals_y_eci, Gals_z_eci, Galileo_synced_stats, t_eval):
    gs_lat_deg = -23.7017       # Latitude of ground station (deg)
    gs_lon_deg = 133.8735       # Longitude of ground station (deg)
    gs_h_km = 0.545             # Height about sea level (km)
    
    num_sats = len(Galileo_synced_stats)
    
    Gals_rng, Gals_az, Gals_el = comp.compute_range_az_el(Gals_x_eci, Gals_y_eci, Gals_z_eci, num_sats, 
                             t_eval, gs_lat_deg, gs_lon_deg, gs_h_km = gs_h_km)
    
    plot.enhanced_range_visibility_analysis(t_eval, Gals_el, Gals_az, Gals_rng, num_sats, min_elevation_deg = 10)
    
    plot.plot_sky_tracks_combined(t_eval, Gals_el, Gals_rng, num_sats, min_elevation_deg = 10)
    
if __name__ == "__main__":
    Gals_x_eci, Gals_y_eci, Gals_z_eci, Galileo_synced_stats, t_eval = question_1_part1()
    question_1_part2(Gals_x_eci, Gals_y_eci, Gals_z_eci, Galileo_synced_stats, t_eval)