import spacetools
import spacetools.constants as const
import A1_computation as comp

import matplotlib.pyplot as plt
import numpy as np

def plot_3d_orbit( r_eci :np.ndarray)-> None:
    """Plots the 3D orbit of the satellite in ECI frame
    Args:
        r_eci (np.ndarrray): Position vector of satellite in ECI frame over time
    Returns:
        None
    """
    traj_eci = r_eci.T
    
    fig_3d = plt.figure()
    ax_3d = fig_3d.add_subplot(111, projection='3d')

    # Use spacetools plotting
    spacetools.plot_orbit_3d(ax_3d, traj_eci, color='red', label='Trajectory', zorder=20)

    ax_3d.set_title('3D Orbit Plot')
    ax_3d.set_xlabel('X Position (km)')
    ax_3d.set_ylabel('Y Position (km)')
    ax_3d.set_zlabel('Z Position (km)')
    ax_3d.set_aspect('equal')

    # Plot Earth sphere (like in your first example)
    earth_radius = const.R_EARTH * 1e-3
    U, V = np.mgrid[0:2*np.pi:100j, 0:np.pi:50j]
    x = earth_radius * np.outer(np.cos(U), np.sin(V))
    y = earth_radius * np.outer(np.sin(U), np.sin(V))
    z = earth_radius * np.outer(np.ones(np.size(U)), np.cos(V))
    ax_3d.plot_surface(x, y, z, color='blue', alpha=0.8, zorder=10)

    ax_3d.view_init(elev=20, azim=50)
    ax_3d.legend()
    plt.show()
    print("3D Orbit plotted!\n")

def plot_ground_track(longitude, latitude, title="Satellite Ground Track"):
    """
    Plot ground track with world map using Cartopy
    
    Args:
        longitude (np.ndarray): Longitude array in degrees [0, 360) or [-180, 180]
        latitude (np.ndarray): Latitude array in degrees [-90, 90]
        title (str): Plot title
    """
        
    latlon = np.array([
        latitude,    # latitudes (your dec_ang)
        longitude       # longitudes (your alpha)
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
        color='red',
        label='Ground Track',
    )

    ax_groundtrack.set_title('Ground Track')
    plt.show()

def plot_sky_tracks(
    times_s : np.ndarray, 
    az_rad:np.ndarray, 
    el_rad : np.ndarray, 
    rng_km : np.ndarray, 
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
    
    # Create visibility mask
    visible_mask = el_rad > np.radians(min_elevation_deg)
    
    pass_starts, pass_ends, total_visible_time, coverage_percentage, total_simulation_time = comp.coverage_analysis(
        times_s, visible_mask, min_elevation_deg=min_elevation_deg)
    
    # Enhanced Range Plot with Pass Analysis
    plt.figure(figsize=(14, 8))
    
    # Plot all data in light gray (below horizon)
    plt.plot(times_s/3600, rng_km, 'lightgray', alpha=0.4, linewidth=1, label=f'Below {min_elevation_deg}° elevation')
    
    # Plot each visible pass separately
    # Every pass a different color
    colors = plt.cm.tab10(np.linspace(0, 1, len(pass_starts)))
    
    
    for i, (start, end) in enumerate(zip(pass_starts, pass_ends)):
        pass_times = times_s[start:end] / 3600  # Convert to hours
        pass_ranges = rng_km[start:end]
        
        # Calculate pass statistics
        duration_min = (times_s[end-1] - times_s[start]) / 60
        max_el_deg = np.degrees(np.max(el_rad[start:end]))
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
    
    # Polar plot remains the same
    if len(pass_starts) > 0:
        azel = np.vstack([az_rad[visible_mask], el_rad[visible_mask]])
        
        fig_azel = plt.figure()
        ax = fig_azel.add_subplot(111, projection='polar')

        spacetools.azimuth_elevation(
            ax,
            azel,
            rstep=10,       
            arrows=True,    
            arrow_interval=10,  
            arrow_kwargs={
                'linewidth': 1,  
                'arrowstyle': '-|>',  
                'mutation_scale': 10,  
            },
            color='blue',
            label='Satellite',
        )
        plt.title(f'Sky Track (Elevation > {min_elevation_deg}°)')
        plt.show()
    else:
        print(f"No passes above {min_elevation_deg}° elevation threshold")
    
    return visible_mask
