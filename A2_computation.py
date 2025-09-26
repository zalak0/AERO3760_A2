from typing import List, Tuple
import random
import numpy as np
import A2_plots_position as plot
import A2_vec_transforms as vt
import A2_formulae as form
import spacetools.constants as const

def position_at_3_times(Gals_position_stats : tuple[dict], 
                        num_sats: int, 
                        points_sim: int):
    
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
            x_eci[i][t] = Gals_position_stats[i]["x_eci"][times[t]]
            y_eci[i][t] = Gals_position_stats[i]["y_eci"][times[t]]
            z_eci[i][t] = Gals_position_stats[i]["z_eci"][times[t]]
            lon[i][t] = Gals_position_stats[i]["alpha"][times[t]]
            lat[i][t] = Gals_position_stats[i]["dec_ang"][times[t]]

    plot.plot_satellites_at_3_times(x_eci, y_eci, z_eci, lat, lon, 
                                    times, time_labels, num_sats)

    # Print selected times for reference
    print(f"Selected time indices: {times}")
    print(f"This represents times: {[t*5 for t in times]} minutes into the simulation")
    
    return x_eci, y_eci, z_eci, lon, lat, times

def compute_range_az_el(Gals_position_stats : tuple[dict], 
                        num_sats : float, times_s : np.ndarray, gs_lat_deg : float, gs_lon_deg : float, 
                        gs_h_km: float =0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    lat_rad = np.radians(gs_lat_deg)
    lon_rad = np.radians(gs_lon_deg)
    r_site_ecef = vt.geodetic_to_ecef(lat_rad, lon_rad, gs_h_km)

    # Initialize the arrays in each satellite's dictionary
    for sat_num in range(num_sats):
        Gals_position_stats[sat_num]["range"] = np.zeros(len(times_s))
        Gals_position_stats[sat_num]["azimuth"] = np.zeros(len(times_s))
        Gals_position_stats[sat_num]["elevation"] = np.zeros(len(times_s))

        # Calculate the range, azimuth and elevation of each satellite over-time
        for iter in range(len(times_s)):
            dt = times_s[iter] - times_s[0]
             
            # Convert ECI to ECEF using the time-dependent rotation
            r_ecef = vt.eci_to_ecef(np.array([Gals_position_stats[sat_num]["x_eci"][iter], 
                                              Gals_position_stats[sat_num]["y_eci"][iter], 
                                              Gals_position_stats[sat_num]["z_eci"][iter]]), 
                                              dt)
            
            # Convert ECEF to ENU 
            enu = vt.ecef_to_enu(r_ecef, r_site_ecef, lat_rad, lon_rad)
            
            # Convert ENU to range, azimuth, elevation
            rng, az, el = vt.enu_to_range_azel(enu)
            Gals_position_stats[sat_num]["range"][iter] = rng
            Gals_position_stats[sat_num]["azimuth"][iter]  = az
            Gals_position_stats[sat_num]["elevation"][iter] = el

    return Gals_position_stats, r_site_ecef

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