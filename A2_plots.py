import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import spacetools
import numpy as np

def plot_ground_track(Galileo_stats, longitude, latitude, title="Satellite Ground Track"):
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

def plot_eci(fig : Figure, ax : Axes, Galileo_eci : tuple[tuple[float]],
             earth_rad : float, satellite : str, show : float = False):
    """Function used to plot the satellite's orbit in the ECI frame in 3D

    Args:
        x (tuple[float]): x component of ECI orbit
        y (tuple[float]): y component of ECI orbit
        z (tuple[float]): z component of ECI orbit
    """
    x, y, z = Galileo_eci
    
    ax.plot(x, y, z, label = "Orbit " + satellite)

    if show:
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
        
def plot_eci_reformatted(Galileo_stats, Gals_x : tuple[float], Gals_y : tuple[float], Gals_z : tuple[float], 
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