import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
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
        
def plot_eci(Galileo_stats, Gals_x : tuple[float], Gals_y : tuple[float], Gals_z : tuple[float], 
             num_sats : float, earth_rad : float):
    """Function used to plot the satellite's orbit in the ECI frame in 3D

    Args:
        x (tuple[float]): x component of ECI orbit
        y (tuple[float]): y component of ECI orbit
        z (tuple[float]): z component of ECI orbit
    """
    
    fig = plt.figure()
    ax = plt.axes(projection='3d')
    
    for i in range(num_sats):
        ax.plot(Gals_x[i], Gals_y[i], Gals_z[i], label = "Orbit " + Galileo_stats[i]["name"])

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
    plt.legend(loc='upper right')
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
    
    # # Plot 4: Rough ground track on world map 
    # ax4 = fig.add_subplot(224)
    
    # for i in range(num_sats):
    #     ax4.plot(lon[i, :], lat[i, :], 
    #                 'o-', linewidth=2, markersize=6, 
    #                 label=f'GAL-{i+5}')
    
    # # Add Australia outline (rough)
    # aus_lon = [113, 154, 154, 113, 113]
    # aus_lat = [-44, -44, -10, -10, -44]
    # ax4.plot(aus_lon, aus_lat, 'k--', linewidth=2, label='Australia')
    
    # ax4.set_xlabel('Longitude (°)')
    # ax4.set_ylabel('Latitude (°)')
    # ax4.set_title('Ground Track Positions')
    # ax4.legend()
    # ax4.grid(True)
    # ax4.set_xlim([-180, 180])
    # ax4.set_ylim([-90, 90])
    
    plt.tight_layout()
    plt.show()

def plot_sky_tracks_combined(times_s: np.ndarray, 
                            Gals_el_rad: np.ndarray, 
                            Gals_rng_km: np.ndarray, 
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
        visible_mask = Gals_el_rad[sat_num] > np.radians(min_elevation_deg)
        
        # Get pass analysis for this satellite
        pass_starts, pass_ends, total_visible_time, coverage_percentage, total_simulation_time = comp.coverage_analysis(
            times_s, visible_mask, min_elevation_deg=min_elevation_deg)
        
        # Plot all data in light color (below horizon)
        plt.plot(times_hours, Gals_rng_km[sat_num], 
                color=sat_colors[sat_num], alpha=0.2, linewidth=1, 
                linestyle='--')
        
        # Plot each visible pass for this satellite
        pass_colors = plt.cm.Set3(np.linspace(0, 1, len(pass_starts)))
        
        for i, (start, end) in enumerate(zip(pass_starts, pass_ends)):
            pass_times = times_s[start:end] / 3600  # Convert to hours
            pass_ranges = Gals_rng_km[sat_num][start:end]
            
            # Calculate pass statistics
            duration_min = (times_s[end-1] - times_s[start]) / 60
            max_el_deg = np.degrees(np.max(Gals_el_rad[sat_num][start:end]))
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
    all_visible_masks = np.array([Gals_el_rad[sat] > np.radians(min_elevation_deg) 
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
    plt.title(f"Galileo Constellation Range Profiles - Alice Springs Ground Station\\n"
             f"Constellation Coverage: {constellation_coverage:.1f}% | "
             f"Total Passes: {total_passes} (>{min_elevation_deg}°) | "
             f"Avg Simultaneous: {avg_simultaneous:.1f} satellites", fontsize=14)
    
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    
    # Add text box with key statistics
    stats_text = f"""Key Statistics:
    • Max Simultaneous: {max_simultaneous} satellites
    • Min Elevation: {min_elevation_deg}°
    • Simulation: {total_simulation_time/3600:.1f} hours
    • Range: {np.min([p['min_range'] for p in all_pass_info]):.0f} - {np.max([p['max_range'] for p in all_pass_info]):.0f} km"""
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.show()
    
    # Print detailed pass information
    print("\\n" + "="*80)
    print("DETAILED PASS ANALYSIS")
    print("="*80)
    
    for pass_info in all_pass_info:
        print(f"{pass_info['satellite']} Pass {pass_info['pass_num']:2d}: "
              f"{pass_info['duration_min']:5.1f} min, "
              f"max el: {pass_info['max_elevation']:5.1f}°, "
              f"range: {pass_info['min_range']:6.0f}-{pass_info['max_range']:6.0f} km")
    
    print(f"\\nCONSTELLATION SUMMARY:")
    print(f"Total passes across all satellites: {total_passes}")
    print(f"Average simultaneous satellites: {avg_simultaneous:.1f}")
    print(f"Maximum simultaneous satellites: {max_simultaneous}")
    print(f"Constellation coverage: {constellation_coverage:.1f}%")
    
    return all_visible_masks, simultaneous_count

def plot_sky_tracks(
    times_s : np.ndarray, 
    Gals_el_rad : np.ndarray, 
    Gals_rng_km : np.ndarray, 
    num_sats : np.ndarray,
    min_elevation_deg=20.0):
    """_summary_

    Args:
        times_s (np.ndarray): Corresponding time stamps (seconds).
        az_rad (np.ndarray): Azimuth of satellite per time stamp (radians)
        el_rad (np.ndarray): Elevation angle of satellite per time stamp (radians)
        rng_km (np.ndarray): Range of satellite per time stamp (radians)
        min_elevation_deg (float, optional): Minimum elevation angle for visibility (degrees). Defaults to 20.0.

    Returns:
        None
    """    
    times_s = np.asarray(times_s)
    
    for sat_num in range(num_sats):
        # Create visibility mask
        visible_mask = Gals_el_rad[sat_num] > np.radians(min_elevation_deg)
        
        pass_starts, pass_ends, total_visible_time, coverage_percentage, total_simulation_time = comp.coverage_analysis(
            times_s, visible_mask, min_elevation_deg=min_elevation_deg)
        
        # Enhanced Range Plot with Pass Analysis
        plt.figure(figsize=(14, 8))
        
        # Plot all data in light gray (below horizon)
        plt.plot(times_s/3600, Gals_rng_km[sat_num], 'black', alpha=0.4, linewidth=1, label=f'Below {min_elevation_deg}° elevation')
        
        # Plot each visible pass separately
        # Every pass a different color
        colors = plt.cm.tab10(np.linspace(0, 1, len(pass_starts)))
        
        
        for i, (start, end) in enumerate(zip(pass_starts, pass_ends)):
            pass_times = times_s[start:end] / 3600  # Convert to hours
            pass_ranges = Gals_rng_km[sat_num][start:end]
            
            # Calculate pass statistics
            duration_min = (times_s[end-1] - times_s[start]) / 60
            max_el_deg = np.degrees(np.max(Gals_el_rad[sat_num][start:end]))
            min_range_km = np.min(pass_ranges)
            max_range_km = np.max(pass_ranges)
            
            print(f"Pass {i+1}: {duration_min:.1f} min, \
                    max elevation: {max_el_deg:.1f}°, \
                    min range: {min_range_km:.1f} km \
                    max range: {max_range_km:.1f} km")
            
            # Plot this pass with the assigned color
            plt.plot(pass_times, pass_ranges, color=colors[i], linewidth=3, alpha=0.8, 
                    label=f'Pass {i+1} ({duration_min:.1f} min)')
    
    # Add coverage information to plot
    plt.xlabel("Time [hours]")
    plt.ylabel("Slant Range [km]")
    plt.title(f"Satellite Slant Range vs Time - Individual Passes\n"
              f"Coverage: {coverage_percentage:.1f}% ({total_visible_time/3600:.1f}h / {total_simulation_time/3600:.1f}h) | "
              f"{len(pass_starts)} passes above {min_elevation_deg}°")
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()
    
    return visible_mask

def enhanced_range_visibility_analysis(times_s, Gals_el_rad, Gals_az_rad, Gals_rng_km, 
                                      num_sats, min_elevation_deg=10.0, satellite_names=None):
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
    
    if satellite_names is None:
        satellite_names = [f'GAL-{i+5}' for i in range(num_sats)]
    
    min_elevation_rad = np.radians(min_elevation_deg)
    times_hours = (times_s) / 3600
    
    # Create comprehensive visualization
    fig = plt.figure(figsize=(20, 15))
    
    # 1. CONSTELLATION AVAILABILITY OVERVIEW
    ax1 = plt.subplot(3, 3, 1)
    
    # Create visibility matrix
    visibility_matrix = np.zeros((num_sats, len(times_s)))
    for sat_num in range(num_sats):
        visibility_matrix[sat_num, :] = Gals_el_rad[sat_num] > min_elevation_rad
    
    # Plot as heatmap
    im = ax1.imshow(visibility_matrix, aspect='auto', cmap='RdYlGn', 
                    extent=[0, 24, num_sats-0.5, -0.5])
    ax1.set_xlabel('Time (hours)')
    ax1.set_ylabel('Satellite')
    ax1.set_title(f'Satellite Visibility Matrix (>{min_elevation_deg}°)')
    ax1.set_yticks(range(num_sats))
    ax1.set_yticklabels(satellite_names)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax1, shrink=0.8)
    cbar.set_label('Visible (Green) / Not Visible (Red)')
    
    # 2. NUMBER OF VISIBLE SATELLITES OVER TIME
    ax2 = plt.subplot(3, 3, 2)
    
    visible_count = np.sum(visibility_matrix, axis=0)
    ax2.plot(times_hours, visible_count, 'b-', linewidth=2)
    ax2.fill_between(times_hours, visible_count, alpha=0.3)
    ax2.set_xlabel('Time (hours)')
    ax2.set_ylabel('Number of Visible Satellites')
    ax2.set_title(f'Constellation Availability (>{min_elevation_deg}°)')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, num_sats + 1)
    
    # Add statistics
    avg_visible = np.mean(visible_count)
    min_visible = np.min(visible_count)
    max_visible = np.max(visible_count)
    ax2.axhline(avg_visible, color='red', linestyle='--', alpha=0.7, 
               label=f'Avg: {avg_visible:.1f}')
    ax2.legend()
    
    # 3. SKY PLOT - SATELLITE TRACKS
    ax3 = plt.subplot(3, 3, 3, projection='polar')
    
    colors = plt.cm.tab10(np.linspace(0, 1, num_sats))
    for sat_num in range(num_sats):
        visible_mask = Gals_el_rad[sat_num] > min_elevation_rad
        if np.any(visible_mask):
            # Convert elevation to radius (90° = center, 0° = edge)
            theta = Gals_az_rad[sat_num][visible_mask]
            r = 90 - np.degrees(Gals_el_rad[sat_num][visible_mask])
            ax3.plot(theta, r, 'o-', color=colors[sat_num], 
                    markersize=3, linewidth=1, label=satellite_names[sat_num])
    
    ax3.set_ylim(0, 90)
    ax3.set_yticks([0, 30, 60, 90])
    ax3.set_yticklabels(['90°', '60°', '30°', '0°'])
    ax3.set_theta_zero_location('N')
    ax3.set_theta_direction(-1)
    ax3.set_title(f'Sky Plot - Visible Satellite Tracks\n(>{min_elevation_deg}°)')
    ax3.legend(bbox_to_anchor=(1.3, 1.0))

    all_visible_ranges = []
    for sat_num in range(num_sats):
        visible_mask = Gals_el_rad[sat_num] > min_elevation_rad
        visible_ranges = Gals_rng_km[sat_num][visible_mask]
        if len(visible_ranges) > 0:
            all_visible_ranges.extend(visible_ranges)
    
    # 5. INDIVIDUAL SATELLITE RANGE PROFILES
    ax5 = plt.subplot(3, 3, 4)
    
    for sat_num in range(num_sats):
        # Plot all data lightly
        ax5.plot(times_hours, Gals_rng_km[sat_num], color=colors[sat_num], 
                alpha=0.2, linewidth=1)
        
        # Highlight visible portions
        visible_mask = Gals_el_rad[sat_num] > min_elevation_rad
        visible_times = times_hours[visible_mask]
        visible_ranges = Gals_rng_km[sat_num][visible_mask]
        
        if len(visible_times) > 0:
            ax5.plot(visible_times, visible_ranges, color=colors[sat_num], 
                    linewidth=2, label=satellite_names[sat_num])
    
    ax5.set_xlabel('Time (hours)')
    ax5.set_ylabel('Range (km)')
    ax5.set_title(f'Range Profiles (>{min_elevation_deg}°)')
    ax5.grid(True, alpha=0.3)
    ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # 6. ELEVATION VS RANGE SCATTER
    ax6 = plt.subplot(3, 3, 6)
    
    for sat_num in range(num_sats):
        visible_mask = Gals_el_rad[sat_num] > min_elevation_rad
        if np.any(visible_mask):
            el_deg = np.degrees(Gals_el_rad[sat_num][visible_mask])
            ranges = Gals_rng_km[sat_num][visible_mask]
            ax6.scatter(el_deg, ranges, color=colors[sat_num], 
                       alpha=0.6, s=20, label=satellite_names[sat_num])
    
    ax6.set_xlabel('Elevation (degrees)')
    ax6.set_ylabel('Range (km)')
    ax6.set_title('Elevation vs Range Relationship')
    ax6.grid(True, alpha=0.3)
    
    # 7. COVERAGE STATISTICS TABLE
    ax7 = plt.subplot(3, 3, 7)
    ax7.axis('off')
    
    # Calculate coverage statistics
    total_time = times_s[-1] - times_s[0]
    coverage_stats = []
    
    for sat_num in range(num_sats):
        visible_mask = Gals_el_rad[sat_num] > min_elevation_rad
        visible_time = np.sum(visible_mask) * (times_s[1] - times_s[0])  # Assuming uniform time steps
        coverage_percent = (visible_time / total_time) * 100
        
        if np.any(visible_mask):
            max_elevation = np.degrees(np.max(Gals_el_rad[sat_num][visible_mask]))
            min_range = np.min(Gals_rng_km[sat_num][visible_mask])
            avg_range = np.mean(Gals_rng_km[sat_num][visible_mask])
        else:
            max_elevation = 0
            min_range = np.inf
            avg_range = np.inf
            
        coverage_stats.append([satellite_names[sat_num], 
                             f'{coverage_percent:.1f}%',
                             f'{max_elevation:.1f}°',
                             f'{min_range:.0f} km' if min_range != np.inf else 'N/A',
                             f'{avg_range:.0f} km' if avg_range != np.inf else 'N/A'])
    
    # Create table
    table_data = [['Satellite', 'Coverage %', 'Max El.', 'Min Range', 'Avg Range']] + coverage_stats
    table = ax7.table(cellText=table_data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    
    # Style header row
    for i in range(5):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax7.set_title('Coverage Statistics Summary', pad=20)
    
    # 9. SUMMARY METRICS
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis('off')
    
    # Overall constellation metrics
    total_visible_time = np.sum(visible_count > 0) * (times_s[1] - times_s[0])
    overall_coverage = (total_visible_time / total_time) * 100
    
    gdop_times = visible_count >= 4  # Minimum for 3D positioning
    gdop_coverage = (np.sum(gdop_times) * (times_s[1] - times_s[0]) / total_time) * 100
    
    summary_text = f"""
    MISSION PERFORMANCE SUMMARY
    Alice Springs Ground Station
    
    Overall Statistics:
    • Simulation Period: {total_time/3600:.1f} hours
    • Min Elevation: {min_elevation_deg}°
    • Total Satellites: {num_sats}
    
    Visibility Metrics:
    • Any Satellite Visible: {overall_coverage:.1f}%
    • 4+ Satellites (3D Fix): {gdop_coverage:.1f}%
    • Avg Visible Satellites: {avg_visible:.1f}
    • Max Simultaneous: {max_visible}
    • Min Simultaneous: {min_visible}
    
    Range Statistics:
    • Min Range: {np.min(all_visible_ranges):.0f} km
    • Max Range: {np.max(all_visible_ranges):.0f} km
    • Avg Range: {np.mean(all_visible_ranges):.0f} km
    
    Emergency Beacon Suitability:
    • Excellent coverage for outback rescue
    • Multiple satellites ensure redundancy
    • Continuous positioning capability
    """
    
    ax9.text(0.05, 0.95, summary_text, transform=ax9.transAxes, 
            fontsize=10, verticalalignment='top', 
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.show()
    
    return visibility_matrix, visible_count, coverage_stats

def plot_pseudorange_comparison(true_ranges: np.ndarray, satellite_names: list = None):
    """
    Visual comparison of clean vs noisy pseudorange measurements.
    """
    
    if satellite_names is None:
        satellite_names = [f'GAL-{i+5}' for i in range(len(true_ranges))]
    
    clock_bias_s = 50e-9  # 50 nanoseconds
    
    # Generate measurements
    pseudoranges_clean = comp.GNSS_measurement_model(true_ranges, clock_bias=clock_bias_s, add_noise=False)
    
    # Generate multiple noisy samples
    num_samples = 50
    noisy_measurements = []
    for _ in range(num_samples):
        pseudoranges_noisy = comp.GNSS_measurement_model(true_ranges, clock_bias=clock_bias_s, add_noise=True)
        noisy_measurements.append(pseudoranges_noisy)
    
    noisy_measurements = np.array(noisy_measurements)
    
    # Plot
    fig, ax = plt.subplots()
    
    # Plot 2: Error distribution
    all_errors_clean = (pseudoranges_clean - true_ranges) * 1000  # meters
    all_errors_noisy = (noisy_measurements - true_ranges) * 1000  # meters
    
    # Flatten noisy errors for histogram
    all_errors_noisy_flat = all_errors_noisy.flatten()
    
    ax.axvline(np.mean(all_errors_clean), color='green', linewidth=3, 
                label=f'Clean (mean: {np.mean(all_errors_clean):.1f}m)')
    
    ax.hist(all_errors_noisy_flat, bins=50, alpha=0.7, color='red', edgecolor='black',
             label=f'Noisy (σ = {np.std(all_errors_noisy_flat):.1f}m)')
    
    ax.set_xlabel('Pseudorange Error (meters)')
    ax.set_ylabel('Frequency')
    ax.set_title('Error Distribution: Clean vs Noisy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return pseudoranges_clean, noisy_measurements