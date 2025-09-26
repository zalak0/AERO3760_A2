import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
import spacetools
import numpy as np

import A2_computation as comp

def plot_ground_track(Galileo_stats, num_sats, Gals_longitudes, Gals_latitudes, title="Satellite Ground Track"):
    """
    Plot ground track with world map using Cartopy
    
    Args:
        longitude (np.ndarray): Longitude array in degrees [-180, 180]
        latitude (np.ndarray): Latitude array in degrees [-90, 90]
        title (str): Plot title
    """
        
    for i in range(num_sats):
        latlon = np.array([
            Gals_latitudes[i],    # latitudes (your dec_ang)
            Gals_longitudes[i]       # longitudes (your alpha)
        ])
        
        fig_groundtrack = plt.figure()
        ax_groundtrack = fig_groundtrack.add_subplot(111)

        spacetools.groundtrack(
            ax_groundtrack,
            latlon,
            arrows=True,                # True by default
            arrow_interval=3000,        # Interval between arrows in km, 3000 by default
            # Optional:
            arrow_kwargs={
                'linewidth': 1,         # Control arrow thickness
                'arrowstyle': '-|>',    # Arrow style, default is '-|>'. Try out '->'
                'mutation_scale': 10,   # Scale the size of the arrowhead (quite sensitive)
            },
            # Matplotlib keyword arguments:
            label= Galileo_stats[i]["name"],
        )

    ax_groundtrack.set_title('Ground Track')
    plt.show()
        
def plot_eci(Gals_position_stats : tuple[dict], num_sats : float, earth_rad : float):
    """Function used to plot the satellite's orbit in the ECI frame in 3D

    Args:
        x (tuple[float]): x component of ECI orbit
        y (tuple[float]): y component of ECI orbit
        z (tuple[float]): z component of ECI orbit
    """
    
    fig = plt.figure()
    ax = plt.axes(projection='3d')
    
    for i in range(num_sats):
        ax.plot(Gals_position_stats[i]["x_eci"], 
                Gals_position_stats[i]["y_eci"], 
                Gals_position_stats[i]["z_eci"], 
                label = "Orbit " + Gals_position_stats[i]["name"])

    # Plot Earth
    # Create a grid of points in spherical coordinates
    u = np.linspace(0, 2 * np.pi, 100)
    v = np.linspace(0, np.pi, 100)

    # Convert spherical coordinates to Cartesian coordinates
    x = earth_rad * np.outer(np.cos(u), np.sin(v))
    y = earth_rad * np.outer(np.sin(u), np.sin(v))
    z = earth_rad * np.outer(np.ones(np.size(u)), np.cos(v))

    # Plot the surface of the sphere (the Earth)
    ax.plot_surface(x, y, z, color='b', rstride=4, cstride=4, alpha=0.4, label = 'Earth')

    # Add labels and legend
    plt.title('Orbit in ECI frame')
    plt.xlabel('x (km)')
    plt.ylabel('y (km)')
    plt.legend(loc='best')
    plt.grid()
    plt.axis('equal')
    plt.show()
    
def plot_satellites_at_3_times(x_eci, y_eci, z_eci, lat, lon, 
                               times, time_labels, num_sats):
    # Create 3D plot
    fig = plt.figure(figsize=(15, 12))
    
    # Plot 1: All satellites at 3 different times
    ax1 = fig.add_subplot(221, projection='3d')
    
    # Earth sphere
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    earth_radius = 6371  # km
    x_earth = earth_radius * np.outer(np.cos(u), np.sin(v))
    y_earth = earth_radius * np.outer(np.sin(u), np.sin(v))
    z_earth = earth_radius * np.outer(np.ones(np.size(u)), np.cos(v))
    ax1.plot_surface(x_earth, y_earth, z_earth, alpha=0.3, color='blue')
    
    # Plot satellites at 3 times with different colors/markers
    colors = ['red', 'green', 'orange']
    markers = ['o', 's', '^']
    
    for t in range(len(times)):
        ax1.scatter(x_eci[:, t], y_eci[:, t], z_eci[:, t], 
                   c=colors[t], marker=markers[t], s=100, 
                   label=f'Time {time_labels[t]} (t={times[t]})')
    
    ax1.set_xlabel('X (km)')
    ax1.set_ylabel('Y (km)')
    ax1.set_zlabel('Z (km)')
    ax1.set_title('Galileo Satellites at 3 Different Epochs')
    ax1.legend()
    
    # Set equal aspect ratio
    max_range = 30000  # Adjust based on your orbital radius
    ax1.set_xlim([-max_range, max_range])
    ax1.set_ylim([-max_range, max_range])
    ax1.set_zlim([-max_range, max_range])
    
    # Plot 2: Individual satellite trajectories
    ax2 = fig.add_subplot(222, projection='3d')
    ax2.plot_surface(x_earth, y_earth, z_earth, alpha=0.3, color='blue')
    
    # Connect the 3 positions for each satellite to show movement
    for i in range(num_sats):
        ax2.plot(x_eci[i, :], y_eci[i, :], z_eci[i, :], 
                'o-', linewidth=2, markersize=6, 
                label=f'GAL-{i+5}' if i < 4 else '')  # Only label first few to avoid clutter
    
    ax2.set_xlabel('X (km)')
    ax2.set_ylabel('Y (km)')
    ax2.set_zlabel('Z (km)')
    ax2.set_title('Satellite Movement Between Epochs')
    if num_sats <= 4:
        ax2.legend()
    
    ax2.set_xlim([-max_range, max_range])
    ax2.set_ylim([-max_range, max_range])
    ax2.set_zlim([-max_range, max_range])
    
    # Plot 3: Top-down view (X-Y plane)
    ax3 = fig.add_subplot(223)
    
    # Earth circle in X-Y plane
    theta = np.linspace(0, 2*np.pi, 100)
    earth_x = earth_radius * np.cos(theta)
    earth_y = earth_radius * np.sin(theta)
    ax3.plot(earth_x, earth_y, 'b-', linewidth=2, label='Earth')
    
    for t in range(len(times)):
        ax3.scatter(x_eci[:, t], y_eci[:, t], 
                   c=colors[t], marker=markers[t], s=100, 
                   label=f'Time {time_labels[t]}')
    
    ax3.set_xlabel('X (km)')
    ax3.set_ylabel('Y (km)')
    ax3.set_title('Top View (X-Y Plane)')
    ax3.legend()
    ax3.grid(True)
    ax3.set_aspect('equal')
    
    # Plot 4: Ground locations on world map
    ax4 = fig.add_subplot(224)
    
    for t in range(len(times)):
        ax4.scatter(lon[:, t], lat[:, t], 
                c=colors[t], marker=markers[t], s=100, 
                label=f'Time {time_labels[t]}')
    
    # Add Australia outline (rough)
    aus_lon = [113, 154, 154, 113, 113]
    aus_lat = [-44, -44, -10, -10, -44]
    ax4.plot(aus_lon, aus_lat, 'k--', linewidth=2, label='Australia (roughly)')
    
    ax4.set_xlabel('Longitude (°)')
    ax4.set_ylabel('Latitude (°)')
    ax4.set_title('Ground Track Positions')
    ax4.legend()
    ax4.grid(True)
    ax4.set_xlim([-180, 180])
    ax4.set_ylim([-90, 90])
    
    plt.tight_layout()
    plt.show()

def plot_sky_tracks_combined(times_s: np.ndarray, 
                            Gals_pos_azel_stats : tuple[dict], 
                            num_sats: int,
                            min_elevation_deg=10.0,
                            satellite_names=None):
    """
    Plot all satellite range profiles on a single graph.
    
    Args:
        times_s (np.ndarray): Corresponding time stamps (seconds)
        Gals_el_rad (np.ndarray): Elevation angles in radians [num_sats, time_points]
        Gals_rng_km (np.ndarray): Ranges in km [num_sats, time_points]
        num_sats (int): Number of satellites
        min_elevation_deg (float): Minimum elevation angle for visibility (degrees)
        satellite_names (list): Optional list of satellite names
    """
    
    times_s = np.asarray(times_s)
    times_hours = times_s / 3600
    
    if satellite_names is None:
        satellite_names = [f'GAL-{i+5}' for i in range(num_sats)]
    
    # Create single figure for all satellites
    plt.figure(figsize=(16, 10))
    
    # Generate distinct colors for each satellite
    sat_colors = plt.cm.tab10(np.linspace(0, 1, num_sats))
    
    # Track overall statistics
    all_pass_info = []
    total_passes = 0
    
    # Loop through each satellite
    for sat_num in range(num_sats):
        # Create visibility mask
        visible_mask = Gals_pos_azel_stats[sat_num]["elevation"] > np.radians(min_elevation_deg)
        
        # Get pass analysis for this satellite
        pass_starts, pass_ends, total_visible_time, coverage_percentage, total_simulation_time = comp.coverage_analysis(
            times_s, visible_mask, min_elevation_deg=min_elevation_deg)
        
        # Plot all data in light color (below horizon)
        plt.plot(times_hours, Gals_pos_azel_stats[sat_num]["range"], 
                color=sat_colors[sat_num], alpha=0.2, linewidth=1, 
                linestyle='--')
        
        # Plot each visible pass for this satellite
        pass_colors = plt.cm.Set3(np.linspace(0, 1, len(pass_starts)))
        
        for i, (start, end) in enumerate(zip(pass_starts, pass_ends)):
            pass_times = times_s[start:end] / 3600  # Convert to hours
            pass_ranges = Gals_pos_azel_stats[sat_num]["range"][start:end]
            
            # Calculate pass statistics
            duration_min = (times_s[end-1] - times_s[start]) / 60
            max_el_deg = np.degrees(np.max(Gals_pos_azel_stats[sat_num]["elevation"][start:end]))
            min_range_km = np.min(pass_ranges)
            max_range_km = np.max(pass_ranges)
            
            # Store pass info for summary
            all_pass_info.append({
                'satellite': satellite_names[sat_num],
                'pass_num': i+1,
                'duration_min': duration_min,
                'max_elevation': max_el_deg,
                'min_range': min_range_km,
                'max_range': max_range_km
            })
            
            total_passes += 1
            
            # Plot this pass with satellite color but different line style/thickness
            if i == 0:  # Only add satellite name to legend once
                plt.plot(pass_times, pass_ranges, 
                        color=sat_colors[sat_num], linewidth=3, alpha=0.8,
                        label=f'{satellite_names[sat_num]} ({len(pass_starts)} passes)')
            else:
                plt.plot(pass_times, pass_ranges, 
                        color=sat_colors[sat_num], linewidth=3, alpha=0.8)
    
    # Calculate overall constellation statistics
    all_visible_masks = np.array([Gals_pos_azel_stats[sat]["elevation"] > np.radians(min_elevation_deg) 
                                 for sat in range(num_sats)])
    any_visible = np.any(all_visible_masks, axis=0)
    constellation_coverage = np.sum(any_visible) / len(times_s) * 100
    
    # Count simultaneous visible satellites
    simultaneous_count = np.sum(all_visible_masks, axis=0)
    avg_simultaneous = np.mean(simultaneous_count)
    max_simultaneous = np.max(simultaneous_count)
    
    # Add formatting
    plt.xlabel("Time [hours]", fontsize=12)
    plt.ylabel("Slant Range [km]", fontsize=12)
    plt.title(f"Galileo Constellation Range Profiles - Alice Springs Ground Station\n"
             f"Constellation Coverage: {constellation_coverage:.1f}% | "
             f"Total Passes: {total_passes} (>{min_elevation_deg}°) | "
             f"Avg Simultaneous: {avg_simultaneous:.1f} satellites", fontsize=14)
    
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    
    plt.tight_layout()
    plt.show()
    
    # Print detailed pass information
    print("\n" + "="*80)
    print("DETAILED PASS ANALYSIS")
    print("="*80)
    
    for pass_info in all_pass_info:
        print(f"{pass_info['satellite']} Pass {pass_info['pass_num']:2d}: "
              f"{pass_info['duration_min']:5.1f} min, "
              f"max el: {pass_info['max_elevation']:5.1f}°, "
              f"range: {pass_info['min_range']:6.0f}-{pass_info['max_range']:6.0f} km")
    
    print(f"\nCONSTELLATION SUMMARY:")
    print(f"Total passes across all satellites: {total_passes}")
    print(f"Average simultaneous satellites: {avg_simultaneous:.1f}")
    print(f"Maximum simultaneous satellites: {max_simultaneous}")
    print(f"Constellation coverage: {constellation_coverage:.1f}%")
    
    return all_visible_masks, simultaneous_count

def enhanced_range_visibility_analysis(times_s, Gals_pos_azel_stats : tuple[dict], 
                                      num_sats, min_elevation_deg=10.0):
    """
    Comprehensive analysis and visualization of satellite visibility and ranges.
    
    Args:
        times_s: Time array in seconds
        Gals_el_rad: Elevation angles in radians [num_sats, time_points]
        Gals_az_rad: Azimuth angles in radians [num_sats, time_points] 
        Gals_rng_km: Ranges in km [num_sats, time_points]
        num_sats: Number of satellites
        min_elevation_deg: Minimum elevation threshold (default 10°)
        satellite_names: List of satellite names (optional)
    """
    
    min_elevation_rad = np.radians(min_elevation_deg)
    times_hours = (times_s - times_s[0]) / 3600
    
    # Create visibility matrix
    visibility_matrix = np.zeros((num_sats, len(times_s)))
    for sat_num in range(num_sats):
        visibility_matrix[sat_num] = Gals_pos_azel_stats[sat_num]["elevation"] > min_elevation_rad
        
    # 1. NUMBER OF VISIBLE SATELLITES OVER TIME
    ax1 = plt.subplot()
    
    visible_count = np.sum(visibility_matrix, axis=0)
    ax1.plot(times_hours, visible_count, 'b-', linewidth=2)
    ax1.fill_between(times_hours, visible_count, alpha=0.3)
    ax1.set_xlabel('Time (hours)')
    ax1.set_ylabel('Number of Visible Satellites')
    ax1.set_title(f'Constellation Availability (>{min_elevation_deg}°)')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, num_sats + 1)
    
    # Add statistics
    avg_visible = np.mean(visible_count)
    ax1.axhline(avg_visible, color='red', linestyle='--', alpha=0.7, 
               label=f'Avg: {avg_visible:.1f}')
    ax1.legend()
    plt.show()
    
    # 2. SKY PLOT - SATELLITE TRACKS    
    fig_azel = plt.figure()
    ax3 = fig_azel.add_subplot(111, projection='polar')
    
    for sat_num in range(num_sats):
        visible_mask = visibility_matrix[sat_num, :].astype(bool)
        
        print(f"Satellite {Gals_pos_azel_stats[sat_num]["name"]}:")
        print(f"  visible_mask shape: {visible_mask.shape}")
        print(f"  visible_mask dtype: {visible_mask.dtype}")
        print(f"  azimuth array shape: {Gals_pos_azel_stats[sat_num]['azimuth'].shape}")
        print(f"  elevation array shape: {Gals_pos_azel_stats[sat_num]['elevation'].shape}")
        
        azel = np.vstack([Gals_pos_azel_stats[sat_num]["azimuth"][visible_mask],
                          Gals_pos_azel_stats[sat_num]["elevation"][visible_mask]])
        
        spacetools.azimuth_elevation(
            ax3,
            azel,
            rstep=10,       # Radial step size in degrees, default is 10
            arrows=True,    # True by default
            arrow_interval=10,  # Interval between arrows, 10 by default
            arrow_kwargs={
                'linewidth': 1,  # Control arrow thickness
                'arrowstyle': '-|>',  # Arrow style, default is '-|>'
                'mutation_scale': 10,  # Scale the size of the arrowhead (quite sensitive)
            },
            # Matplotlib keyword arguments:
            label=Gals_pos_azel_stats[sat_num]["name"],
        )
    plt.show()

    return visibility_matrix