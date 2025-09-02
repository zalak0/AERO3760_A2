# Name: Zahi Al-Aker
# SID: 530478294

import spacetools.constants as const
import astropy.units as u

import A1_form as form
import A1_vec_transforms as vt
import A1_plots as plot
import A1_computation as comp
import A1_orb_determination as od
import math as m
import numpy as np
    
def question_1(a, e, i, RAAN, arg_per, f0, mu):
    h = form.find_angular_momentum(a, e, mu)

    # Convert elements -> state vector (ECI)
    r_vec = form.radial_vector(a, e, f0, mu)
    v_vec = form.velocity_vector(e, h, f0, mu)
    state0 = [*r_vec, *v_vec]

    # Orbital period
    T = form.find_orbital_period(a, mu)
    print(f"Orbital Period (s): {T:.3f}\n")

    simulation_time = 24*3600  # seconds

    # Propagate in perifocal frame
    rx, ry, rz, t_eval = comp.sim_orbit(state0, simulation_time, mu)
    
    # Convert from Perifocal to ECI frame
    rx_eci= vt.perifocal_to_eci(rx, i, RAAN, arg_per)
    ry_eci= vt.perifocal_to_eci(ry, i, RAAN, arg_per)
    rz_eci= vt.perifocal_to_eci(rz, i, RAAN, arg_per)

    # defining time array for ground track
    alpha, dec_ang = vt.eci_to_lla((rx_eci, ry_eci, rz_eci), const.ROT_V_EARTH, t_eval)
    
    # Plot 3d-plot and ground-track
    plot.plot_3d_orbit(rx_eci, ry_eci, rz_eci)
    plot.plot_ground_track_cartopy(alpha, dec_ang)

    return rx_eci, ry_eci, rz_eci, t_eval

def question_2(rx_eci, ry_eci, rz_eci, t_eval, mu ):
    gs_lat_deg = -33.42
    gs_lon_deg = 149.58
    gs_h_km = 0.67
    
    # ---- Part 1: Range, Azimuth, Elevation ----
    r_site_ecef, rng_km, az_rad, el_rad = comp.compute_range_az_el(rx_eci, ry_eci, rz_eci, t_eval, 
                                                 gs_lat_deg, gs_lon_deg, gs_h_km = gs_h_km)

    # Save plots for appendix
    # Integrated coverage analysis with plotting
    visible_mask = plot.plot_sky_tracks(t_eval, az_rad, el_rad, rng_km, 
                                           save_prefix="sat_over_USYD", min_elevation_deg=20.0)
    
    # ---- Part 2: Orbit Determination ----
    # Select realistic position vectors for each method
    gibbs_vecs, lambert_vecs, lambert_dt, los_unit, random_idx \
        = comp.random_state_vector(rx_eci, ry_eci, rz_eci, visible_mask, t_eval, gs_lon_deg, gs_lat_deg, gs_h_km=gs_h_km)


    # Gibbs Method
    print("\n[Gibbs Method]")
    v2_gibbs = od.gibbs(gibbs_vecs[0], gibbs_vecs[1], gibbs_vecs[2], mu)
    comp.orbital_elements_from_state(gibbs_vecs[1], v2_gibbs, mu)
    
    # Lambert Method
    print("\n[Lambert Method]")
    v1_lamb, v2_lamb = od.lambert(lambert_vecs[0], lambert_vecs[1], lambert_dt, mu, is_prograde=True)  
    print(v2_lamb)
    comp.orbital_elements_from_state(lambert_vecs[1], v2_lamb, mu)

    r_eci = np.array([
        [rx_eci[i], ry_eci[i], rz_eci[i]] for i in random_idx
    ])
    print(f"time: {t_eval[random_idx]}")

    # Gauss Method  
    print("\n[Gauss Method]")
    r2_vec, v2_gauss = od.gauss((los_unit[0], r_site_ecef, t_eval[random_idx[0]]),
                                (los_unit[1], r_site_ecef, t_eval[random_idx[1]]),
                                (los_unit[2], r_site_ecef, t_eval[random_idx[2]]), 
                                mu)
    comp.orbital_elements_from_state(r2_vec, v2_gauss, mu)
    
if __name__ == "__main__":
    # Defining base constants
    earth_rad = const.R_EARTH / 1000  # km
    mu = const.MU_EARTH / 1e9         # km^3/s^2
    
    # Known orbital elements (see 2.1 in report)
    a = (earth_rad + 5000) * u.km   # semi-major axis (km)
    e = 0.0 * u.one                # eccentricity
    i = 34.0 * u.deg        # inclination (rad)
    RAAN = 150.0 * u.deg           # Random RAAN value
    arg_per = 0.0  * u.deg         # N/A for circular orbits
    f0 = 0.0  * u.deg              # initial true anomaly (rad)
    epoch = Time("2025-08-05 00:00:00", scale="utc")
    
    rx_eci, ry_eci, rz_eci, t_eval= question_1(a, e, i, RAAN, arg_per, f0, mu)
    question_2(rx_eci, ry_eci, rz_eci, t_eval, mu)

