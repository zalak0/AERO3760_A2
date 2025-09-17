import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import spacetools
import numpy as np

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
    