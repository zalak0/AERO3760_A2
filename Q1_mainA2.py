import spacetools.constants as const
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

import A2_simulation as sim
import A2_plots_position as plot_pos
import A2_TLEs as tle
import A2_vec_transforms as vt
import A2_computation as comp
import A2_NLSS as nlss
import A2_plots_NLSS as plot_nlss


def question_1_part1():
    mu = const.MU_EARTH/1e9 #In km^3/s^2
    earth_rad = const.R_EARTH/1e3 # In km
    omega_e = const.ROT_V_EARTH
    
    TLE_file = "Galileo_TLE.txt"
    
    # Define satellite positions in your file (assuming 3-line format)
    Galileo_extract_info = [
        ("GSAT0201 (GALILEO 5)", 1, 2),
        ("GSAT0203 (GALILEO 7)", 4, 5),
        ("GSAT0205 (GALILEO 9)", 7, 8),
        ("GSAT0206 (GALILEO 10)", 10, 11),
        ("GSAT0211 (GALILEO 14)", 13, 14),
        ("GSAT0215 (GALILEO 19)", 16, 17),
        ("GSAT0226 (GALILEO 31)", 19, 20),
        ("GSAT0232 (GALILEO 32)", 22, 23),
    ]
    num_sats = len(Galileo_extract_info)
    
    # Selecting reference date of 14/09/2025
    Galileo_synced_stats = tle.deduce_tle_with_sync(TLE_file, Galileo_extract_info, 2025, 9, 14)
    
    # Simulate ground-track for 24 hours
    time_sim = 24 * 3600
    points_sim = int(time_sim/(5 * 60))     # Time of simulation/increment for amount of points to simulate

    # Simulate ground-tracks for ideal and j2 and output tuples of arrays
    Gals_position_stats, t_eval= \
        sim.sim_orbits_and_gt(Galileo_synced_stats, num_sats, 
                                         time_sim, points_sim, omega_e, mu, earth_rad)

    # Orbit in ECI frame
    plot_pos.plot_eci(Gals_position_stats, len(Gals_position_stats), earth_rad)

    comp.position_at_3_times(Gals_position_stats, num_sats, points_sim)  
    
    return Gals_position_stats, t_eval
    
def question_1_part2(Gals_position_stats, t_eval):
    gs_lat_deg = -23.7017       # Latitude of ground station (deg)
    gs_lon_deg = 133.8735       # Longitude of ground station (deg)
    gs_h_km = 0.545             # Height about sea level (km)
    
    num_sats = len(Gals_position_stats)
    
    Gals_pos_azel_stats, r_site_ecef = comp.compute_range_az_el(Gals_position_stats, num_sats, 
                             t_eval, gs_lat_deg, gs_lon_deg, gs_h_km = gs_h_km)
    
    visibility_matrix = plot_pos.enhanced_range_visibility_analysis(t_eval, Gals_pos_azel_stats, num_sats, min_elevation_deg = 10)
    
    plot_pos.plot_sky_tracks_combined(t_eval, Gals_pos_azel_stats, num_sats, min_elevation_deg = 10)
    
    # Clean data (no noise)
    clean_psuedo_predict_stats = \
            nlss.solve_GNSS_position(Gals_position_stats, r_site_ecef, visibility_matrix, t_eval)
            
    # Noisy data (Gaussian noise)
    noisy_psuedo_predict_stats \
            = nlss.solve_GNSS_position(Gals_position_stats, r_site_ecef, visibility_matrix, t_eval, noise = True)

    # Position error plots 
    plot_nlss.plot_estimated_receiver(clean_psuedo_predict_stats["est_lons"], 
                                 clean_psuedo_predict_stats["est_lats"],
                                 noisy_psuedo_predict_stats["est_lons"], 
                                 noisy_psuedo_predict_stats["est_lats"],
                                 gs_lon_deg, gs_lat_deg)
    
    timesteps = clean_psuedo_predict_stats["measured_epochs"] * (t_eval[1] - t_eval[0]) / 3600
    
    # DOP evolution: 
    plot_nlss.plot_DOP_evolution(clean_psuedo_predict_stats, timesteps)
    plot_nlss.plot_DOP_correlation_analysis(clean_psuedo_predict_stats, 
                                    noisy_psuedo_predict_stats,
                                   clean_psuedo_predict_stats["err_mags"], 
                                   noisy_psuedo_predict_stats["err_mags"],
                                   timesteps, timesteps)
    
if __name__ == "__main__":
    Gals_position_stats, t_eval = question_1_part1()
    question_1_part2(Gals_position_stats, t_eval)