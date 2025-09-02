import spacetools 
import spacetools.constants as sc
import matplotlib.pyplot as plt
import numpy as np

def enu_conversion(azimuth: np.ndarray, elevation: np.ndarray, range_km: np.ndarray) -> np.ndarray:
    """
    Convert Azimuth, Elevation, Range coordinates to ENU coordinates.
    """ 
    
    e = np.cos(np.radians(elevation)) * np.sin(np.radians(azimuth))* range_km
    n = np.cos(np.radians(elevation)) * np.cos(np.radians(azimuth)) * range_km
    u = np.sin(np.radians(elevation)) * range_km
    
    enu = np.array([e, n, u])
    print(f"ENU Coordinates: {enu}")
    return enu

# Data from table
time = ["00:00", "00:01", "00:02", "00:03", "00:04"]
azimuth = np.array([145.2, 147.8, 150.6, 153.9, 157.5])  # degrees
elevation = np.array([12.5, 15.0, 18.1, 21.4, 24.8])     # degrees
range_km = np.array([1840, 1795, 1750, 1710, 1680])      # km

enu = enu_conversion(azimuth, elevation, range_km)

azel = np.deg2rad(np.vstack([azimuth, elevation]))

# ---------- Plot azimuth and elevation
fig_azel = plt.figure()
ax = fig_azel.add_subplot(111, projection='polar')

spacetools.azimuth_elevation(
    ax,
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
    color='blue',
    label='Satellite',
)

ax.set_title('Azimuth and Elevation Plot with Three Visibility Periods')
ax.legend(loc='upper right')

# Create figure
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Plot the curve
ax.plot(enu[0], enu[1], enu[2], marker='o', color='b')

# Labels
ax.set_xlabel('East (km)')
ax.set_ylabel('North (km)')
ax.set_zlabel('Up (km)')

ax.set_title('Satellite Pass (Azimuth-Elevation-Range)')

# Show plot
plt.show()
