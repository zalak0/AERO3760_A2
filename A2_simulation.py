from scipy.integrate import solve_ivp
import numpy as np

import A2_vec_transforms as vt
import A2_formulae as form

def orbital_derivatives(t : tuple[float], y : tuple[float], eccentricity: float,
                        semimajor_axis : float, inc_ang : float, jtwo : float, period : float,
                        earth_rad : float, mu : float, string : str) -> np.ndarray:
    """Differential/defining function of the satellite, calculating the derivative of
    right angle of ascension, argument of perigee, and mean anomaly using numerical
    analysis (solve_ivp)

    Args:
        t (tuple[float]): Time of simulation
        y (tuple[float]): Array of current right angle of ascension
                        argument of perigee and mean anomaly
        eccentricity (float)
        semimajor_axis (float)
        inc_ang (float): inclination angle
        jtwo (float): J2 pertubation constant
        period (float)
        earth_rad (float): Radius of earth
        mu (float): Gravitational constant
        string (str): String identifying if the orbit takes into account J2 or not

    Returns:
        np.ndarray: Array of differential values to update y
    """

    raan_dot = 0
    omega_dot = 0

    # Rates of change of the orbital elements
    draan_dt = raan_dot
    domega_dt = omega_dot
    dmean_dt = 2 * np.pi / period

    return [draan_dt, domega_dt, dmean_dt]

def sim_ground_track(
    Galileo_tle : tuple[float], 
    period : float, semimajor_axis : float, 
    omega_e : float, mu : float, time_sim : tuple[float], 
    points_sim : int, vel = 0
    ) -> tuple[np.ndarray, np.ndarray,np.ndarray, np.ndarray, np.ndarray]:
    
    """Simulates the ground-track of a satellite in semi-ideal conditions (without account of J2)

    Args:
        Galileo_tle tuple[float] = Includes  inclination angle (deg), Right angle of ascension (deg), eccentricity,
                                    Argument of perigee (deg), mean_anomaly (deg) and mean motion (rev/day)
        period (float): 
        omega_e (float): Rotational constant of Earth (rad/s)
        mu (float): Gravitational constant
        time_sim (tuple[float]): Simulation time (s)
        points_sim (tuple[float]): Frequency of calculation within simulation

    Returns:
        tuple[np.ndarray, np.ndarray]: latitude and longitude arrays to plot
        aswell as x,y and z components of ECI orbit
    """
    inc_ang, raan, eccentricity, arg_per, mean_anomaly, _ = Galileo_tle
    
    print("Simulating orbit for ...")

    # The time the satellite has covered w.r.t perigee
    t0 = np.radians(mean_anomaly)/(2*np.pi) * period

    # Initial vector for numerical analysis
    y0 = [np.radians(raan), np.radians(arg_per), np.radians(mean_anomaly)]

    # The time span of the simulation
    t_span = [t0, t0 + time_sim]

    # The amount of points that will be calculated within the
    # respected time span.
    t_eval = np.linspace(t_span[0], t_span[1], int(points_sim))

    # Solve the differential equations
    sol = solve_ivp(orbital_derivatives, t_span, y0, args=(eccentricity, semimajor_axis,
                                                           inc_ang, 0, period, 0 ,
                                                           mu, "ideal"), t_eval=t_eval)

    # Extract results
    raan_sol, omega_sol, mean_anomaly_sol = sol.y

    # Simulate the latitude and longitude of the satellite (to represent ground-track)
    alpha, dec_ang, x_eci, y_eci, z_eci, v_eci =  sim_orbit_values(eccentricity, semimajor_axis,
                                                            inc_ang, t_eval, raan_sol,
                                                            omega_sol, mean_anomaly_sol,
                                                            omega_e, mu)
    if vel:
        return (x_eci, y_eci, z_eci), v_eci
    else:
        return (alpha, dec_ang), (x_eci, y_eci, z_eci)
    
def sim_ground_track_reformatted(
    Galileo_stats, num_sats, time_sim, points_sim, 
    omega_e, mu, earth_rad ) -> tuple[np.ndarray, np.ndarray,np.ndarray, np.ndarray, np.ndarray]:
    
    """Simulates the ground-track of a satellite in semi-ideal conditions (without account of J2)

    Args:
        Galileo_tle tuple[float] = Includes  inclination angle (deg), Right angle of ascension (deg), eccentricity,
                                    Argument of perigee (deg), mean_anomaly (deg) and mean motion (rev/day)
        period (float): 
        omega_e (float): Rotational constant of Earth (rad/s)
        mu (float): Gravitational constant
        time_sim (tuple[float]): Simulation time (s)
        points_sim (tuple[float]): Frequency of calculation within simulation

    Returns:
        tuple[np.ndarray, np.ndarray]: latitude and longitude arrays to plot
        aswell as x,y and z components of ECI orbit
    """
    
    alpha_sats = np.zeros((num_sats, points_sim))
    dec_ang_sats = np.zeros((num_sats, points_sim))
    x_eci_sats = np.zeros((num_sats, points_sim))
    y_eci_sats = np.zeros((num_sats, points_sim))
    z_eci_sats = np.zeros((num_sats, points_sim))
    
    for i in range(num_sats):
        
        print(f"Simulating orbit for {Galileo_stats[i]["name"]}...")
        period, semimajor_axis = \
            form.calculate_orbital_parameters(Galileo_stats[i]["eccentricity"],
                                              Galileo_stats[i]["mean_motion"],
                                              mu, earth_rad)

        # The time the satellite has covered w.r.t perigee
        t0 = np.radians(Galileo_stats[i]["mean_anomaly"])/(2*np.pi) * period

        # Initial vector for numerical analysis
        y0 = [np.radians(Galileo_stats[i]["raan"]), 
              np.radians(Galileo_stats[i]["arg_perigee"]), 
              np.radians(Galileo_stats[i]["mean_anomaly"])]

        # The time span of the simulation
        t_span = [t0, t0 + time_sim]

        # The amount of points that will be calculated within the
        # respected time span.
        t_eval = np.linspace(t_span[0], t_span[1], int(points_sim))

        # Solve the differential equations
        sol = solve_ivp(orbital_derivatives, 
                        t_span, y0, 
                        args=(Galileo_stats[i]["eccentricity"], semimajor_axis,
                              Galileo_stats[i]["inclination"], 0, period, 0 ,
                              mu, "ideal"), t_eval=t_eval)

        # Extract results
        raan_sol, omega_sol, mean_anomaly_sol = sol.y

        # Simulate the latitude and longitude of the satellite (to represent ground-track)
        alpha, dec_ang, x_eci, y_eci, z_eci, v_eci =  \
                sim_orbit_values(Galileo_stats[i]["eccentricity"], semimajor_axis,
                                 Galileo_stats[i]["inclination"], t_eval, raan_sol,
                                 omega_sol, mean_anomaly_sol,
                                 omega_e, mu)

        alpha_sats[i] = alpha
        dec_ang_sats[i] = dec_ang
        x_eci_sats[i] = x_eci
        y_eci_sats[i] = y_eci
        z_eci_sats[i] = z_eci

    return alpha_sats, dec_ang_sats, x_eci_sats, y_eci_sats, z_eci_sats


def sim_orbit_values(
    eccentricity : float, semimajor_axis : float, inc_ang : float,
    t_eval : tuple[float], 
    raan_sol : tuple[float], omega_sol : tuple[float], mean_anomaly_sol : tuple[float], 
    omega_e : float, mu : float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    """With the change in significant parameters known, this function calculates the
    the arrays for the ground-track of the satellite and the component arrays of the
    ECI orbit

    Args:
        eccentricity (float)
        semimajor_axis (float)
        inc_ang (float): inclination angle
        
        t_eval (tuple[float]): Frequency of calculations within time span
        
        raan_sol (tuple[float]): Change in right angle of ascension
                                for every point of calculation
        omega_sol (tuple[float]): Change in argument of perigee
                                for every point of calculation
        mean_anomaly_sol (tuple[float]): Change in mean anomaly
                                        for every point of calculation
                                        
        omega_e (float): Rotational constant of Earth (rad/s)
        mu (float): Gravitational constant

    Returns:
        longitude and latitude arrays and x,y and z components of ECI orbit
    """
    # Initialise arrays for plotting
    x_eci = np.zeros(len(t_eval))
    y_eci = np.zeros(len(t_eval))
    z_eci = np.zeros(len(t_eval))
    v_eci = np.zeros((len(t_eval), 3))
    alpha = np.zeros(len(t_eval))
    dec_ang = np.zeros(len(t_eval))

    # Simulate the latitude and longitude of the satellite (to represent ground-track)
    for i in range(len(t_eval)):
        # Find true anomaly, since mean anomaly changes due to J2
        theta = form.mean_to_true_anomaly(mean_anomaly_sol[i], eccentricity)

        # Find radius of satellite in perifocal frame then switch to ECI frame
        r_pff, v_pff = vt.elements_to_perifocal(semimajor_axis, eccentricity, theta, mu)
        r_eci = vt.perifocal_to_eci(r_pff, np.radians(inc_ang), raan_sol[i], omega_sol[i])
        v_eci[i, :] = vt.perifocal_to_eci(v_pff, np.radians(inc_ang), raan_sol[i], omega_sol[i])

        # Extract ECI radius vector into component form for plotting
        x_eci[i] = r_eci[0]
        y_eci[i] = r_eci[1]
        z_eci[i] = r_eci[2]

        # Find longitude and latitude values using ECI radius vector
        alpha[i], dec_ang[i] = vt.eci_to_lla(r_eci, omega_e, t_eval[i])

    return alpha, dec_ang, x_eci, y_eci, z_eci, v_eci
