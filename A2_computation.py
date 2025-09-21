import random
import numpy as np
import A2_plots as plot
import A2_vec_transforms as vt
import spacetools.constants as const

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

# Compute range, azimuth, elevation from ECI coordinates
def compute_range_az_el(Gals_x_eci : np.ndarray, Gals_y_eci :np.ndarray, Gals_z_eci :np.ndarray, 
                        num_sats : float, times_s : np.ndarray, gs_lat_deg : float, gs_lon_deg : float, 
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

    az_list = np.zeros((num_sats, len(times_s)))
    el_list = np.zeros((num_sats, len(times_s)))
    rng_list = np.zeros((num_sats, len(times_s)))


    # Calculate the range, azimuth and elevation of each satellite over-time
    for sat_num in range(num_sats):
        for iter in range(len(times_s)):
            # Convert ECI to ECEF using the time-dependent rotation
            r_ecef = vt.eci_to_ecef(np.array([Gals_x_eci[sat_num][iter], 
                                              Gals_y_eci[sat_num][iter], 
                                              Gals_z_eci[sat_num][iter]]), const.ROT_V_EARTH, times_s[iter])
            
            # Convert ECEF to ENU 
            enu = vt.ecef_to_enu(r_ecef, r_site_ecef, lat_rad, lon_rad)
            
            # Convert ENU to range, azimuth, elevation
            rng, az, el = vt.enu_to_range_azel(enu)
            rng_list[sat_num][iter] = rng
            az_list[sat_num][iter] = az
            el_list[sat_num][iter] = el

    return np.array(rng_list), np.array(az_list), np.array(el_list)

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

import numpy as np
import matplotlib.pyplot as plt

def GNSS_measurement_model(
    true_ranges: np.ndarray,
    clock_bias: float = 50e-9,  # Clock bias in seconds (20-100 nanoseconds)
    gauss_noise_std: float = 2.0,  # Gaussian noise std dev in meters
    add_noise: bool = True  # Whether to add noise (for clean vs noisy case)
) -> np.ndarray:
    """
    Generate pseudorange measurements using: ρ = TrueRange + cΔt + η
    
    Args:
        true_ranges: True geometric ranges in km
        clock_bias: Clock bias in seconds (20-100 nanoseconds as specified)
        gauss_noise_std: Standard deviation of Gaussian noise in meters
        add_noise: If False, sets noise to 0 (clean case)
    
    Returns:
        pseudorange_measurements: Pseudorange measurements in km
    """
    
    N = len(true_ranges)
    c = 299792458  # Speed of light in m/s
    c_km = c / 1000  # Speed of light in km/s
    
    # Initialize pseudorange array
    pseudorange_pred = np.empty(N)
    
    # Calculate each pseudorange measurement
    for i in range(N):
        # True geometric range (km)
        true_range = true_ranges[i]
        
        # Clock bias term: c * Δt (convert to km)
        clock_error_km = c_km * clock_bias
        
        # Noise term: η (convert from meters to km)
        if add_noise:
            noise_km = np.random.normal(0, gauss_noise_std / 1000)  # Convert m to km
        else:
            noise_km = 0.0  # Clean case
        
        # Pseudorange equation: ρ = TrueRange + cΔt + η
        pseudorange_pred[i] = true_range + clock_error_km + noise_km
    
    return pseudorange_pred

def demonstrate_assignment_cases(true_ranges: np.ndarray, satellite_names: list = None):
    """
    Demonstrate both clean and noisy cases as required by assignment.
    """
    
    if satellite_names is None:
        satellite_names = [f'GAL-{i+5}' for i in range(len(true_ranges))]
    
    # Assignment parameters
    clock_bias_ns = 50  # nanoseconds (within 20-100 ns range)
    clock_bias_s = clock_bias_ns * 1e-9  # Convert to seconds
    noise_std_m = 2.0  # meters
    
    print("ASSIGNMENT PSEUDORANGE GENERATION")
    print("=" * 50)
    print(f"Clock bias: {clock_bias_ns} nanoseconds ({clock_bias_s:.2e} seconds)")
    print(f"Noise standard deviation: {noise_std_m} meters")
    print()
    
    # Case 1: Clean (no noise)
    print("CASE 1: CLEAN (η = 0)")
    print("-" * 25)
    pseudoranges_clean = GNSS_measurement_model(
        true_ranges, 
        clock_bias=clock_bias_s, 
        add_noise=False
    )
    
    clock_error_km = 299792.458 * clock_bias_s
    
    print(f"Clock bias error: {clock_error_km*1000:.3f} meters")
    print("Satellite | True Range | Pseudorange | Error")
    print("-" * 50)
    
    for i in range(len(true_ranges)):
        error_m = (pseudoranges_clean[i] - true_ranges[i]) * 1000
        print(f"{satellite_names[i]:8s} | {true_ranges[i]:8.2f} km | {pseudoranges_clean[i]:9.2f} km | {error_m:6.3f} m")
    
    print()
    
    # Case 2: Noisy
    print("CASE 2: NOISY (σ = 2 meters)")
    print("-" * 30)
    
    # Generate multiple noisy samples to show variability
    num_samples = 5
    print("Sample | Satellite | True Range | Pseudorange | Total Error")
    print("-" * 65)
    
    for sample in range(num_samples):
        pseudoranges_noisy = GNSS_measurement_model(
            true_ranges, 
            clock_bias=clock_bias_s, 
            add_noise=True,
            gauss_noise_std=noise_std_m
        )
        
        for i in range(min(3, len(true_ranges))):  # Show first 3 satellites per sample
            total_error_m = (pseudoranges_noisy[i] - true_ranges[i]) * 1000
            print(f"{sample+1:4d}   | {satellite_names[i]:8s} | {true_ranges[i]:8.2f} km | {pseudoranges_noisy[i]:9.2f} km | {total_error_m:7.3f} m")
        
        if sample < num_samples - 1:
            print("       |          |            |             |")
    
    # Statistical analysis
    print(f"\nSTATISTICAL ANALYSIS ({num_samples*100} samples)")
    print("-" * 40)
    
    all_errors = []
    for _ in range(num_samples * 100):
        pseudoranges_noisy = GNSS_measurement_model(
            true_ranges, 
            clock_bias=clock_bias_s, 
            add_noise=True,
            gauss_noise_std=noise_std_m
        )
        errors_m = (pseudoranges_noisy - true_ranges) * 1000
        all_errors.extend(errors_m)
    
    all_errors = np.array(all_errors)
    
    print(f"Mean error: {np.mean(all_errors):.3f} ± {np.std(all_errors):.3f} meters")
    print(f"Expected error: {clock_error_km*1000:.3f} ± {noise_std_m:.3f} meters")
    print(f"Clock bias dominates: {clock_error_km*1000:.1f}m >> {noise_std_m:.1f}m noise")
    
    return pseudoranges_clean, pseudoranges_noisy

# Example usage for your assignment:
if __name__ == "__main__":
    # Example with your Galileo satellites
    example_ranges = np.array([20150, 22300, 24100, 18900, 21700, 23500, 19800, 25200])  # km
    satellite_names = ['GAL-5', 'GAL-6', 'GAL-7', 'GAL-8', 'GAL-9', 'GAL-10', 'GAL-11', 'GAL-12']
    
    # Demonstrate both cases
    clean_pseudoranges, noisy_pseudoranges = demonstrate_assignment_cases(example_ranges, satellite_names)
    
    # Create visualization
    plot.plot_pseudorange_comparison(example_ranges, satellite_names)