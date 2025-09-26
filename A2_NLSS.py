
import numpy as np
import A2_vec_transforms as vt
import A2_formulae as form
import spacetools.constants as const

def solve_GNSS_position(
    Gals_position_stats : tuple[dict],
    r_site_ecef : np.ndarray,
    visibility_matrix : float, 
    t_eval : float,
    noise : bool = False,
    x_init: np.ndarray = np.zeros(4,),
    weight: np.ndarray = None,
    max_iter: int = 50,
    tol: float = 1e-6
) -> np.ndarray:
    """Solves for the ECEF position and clock bias of a GNSS receiver.

    Args:
        gnss_measurements (List[Tuple[np.ndarray, float]]): List of GNSS measurements,
            where each GNSS measurement is a Tuple containing the ECEF position of a
            GNSS satellite and the pseudo-range of the GNSS receiver to the satellite.
        x_init (np.ndarray, optional): Initial guess for the GNSS receiver state vector
            i.e. [x, y, z, clock_bias]. Defaults to np.zeros((4,1)).
        weight (np.ndarray, optional): Weighting matrix for the least squares solution
            with the dimensions (N, N) where N is the number of gnss_measurements. If None,
            the identity matrix will be used. Defaults to np.eye(N).
        max_iter (int, optional): Maximum number of iterations for the optimization. Defaults to 20.
        tol (float, optional): Tolerance for solution convergence. Defaults to 1e-6.

    Returns:
        np.ndarray: Estimated ECEF position and clock bias of the GNSS receiver.
    """
    visible_count = np.sum(visibility_matrix, axis=0)

    # Step 1. Find all epochs with >=4 visible satellites
    valid_epochs = np.where(visible_count >= 4)[0]

    err_mags = []
    est_lons = []
    est_lats = []
    well_spaced_epochs = []
    num_satellites = []
    
    gdop_epochs = []
    pdops_epochs = []
    hdop_epochs = []
    vdop_epochs = []
    tdop_epochs = []

    # Find receiver location at different times/epochs
    
    for chosen_epoch in valid_epochs:
        # Extract pseudoranges + sat positions for those satellites
        gnss_measurements = []
        
        # Find which satellites are visible at that epoch
        visible_sats = np.where(visibility_matrix[:, chosen_epoch])[0]
        print(f"\nNumber of visible satellite (t = {chosen_epoch*(t_eval[1] - t_eval[0])/3600 :.2f}h): {len(visible_sats)}")
                    
        dt = t_eval[chosen_epoch] - t_eval[0]
        
        for sat_idx in visible_sats:
            # Calculate measured psuedorange from true range
            rho = form.psuedorange(Gals_position_stats[sat_idx]["range"][chosen_epoch], noise)
            
            sat_pos_eci = np.array([Gals_position_stats[sat_idx]["x_eci"][chosen_epoch], 
                                    Gals_position_stats[sat_idx]["y_eci"][chosen_epoch], 
                                    Gals_position_stats[sat_idx]["z_eci"][chosen_epoch]])

            # 3. Convert ECI to ECEF using the correct transmission time
            sat_pos_ecef = vt.eci_to_ecef(sat_pos_eci, dt)
            
            gnss_measurements.append((sat_pos_ecef, rho))
        
        # prepare pseudoranges vector
        pseudoranges = np.array([m[1] for m in gnss_measurements], dtype=float)  # shape (M,)
            
        N = len(gnss_measurements)  # number of measurements (satellites) at this epoch
        weight = np.eye(N)
        
        if N < 4:
            raise ValueError("At least 4 GNSS measurements are required for a valid single-epoch solution.")

        x_est = np.array(x_init, dtype=float).copy()
        
        for i in range(max_iter):
            H = GNSS_jacobian(gnss_measurements, x_est)            # shape (M,4)
            rho_pred = GNSS_measurement_model(gnss_measurements, x_est)  # shape (M,)
            residual = pseudoranges - rho_pred                    # shape (M,)
            
            A = H.T @ weight @ H
            B = H.T @ weight @ residual
            delta_x = np.linalg.solve(A, B)
            
            x_est = x_est + delta_x

            if np.linalg.norm(delta_x) < tol:
                break

        GDOP, PDOP, HDOP, VDOP, TDOP = DOP(H)

        x_est_eci = vt.eci_to_ecef(x_est[:3], dt, reverse = True)
        est_lon, est_lat = vt.eci_to_lla(x_est_eci, dt)

        print(f"Estimated ECEF position and clock bias: {x_est}")
        print(f"Clock bias (S) = {x_est[3]/(const.c/1000):.2e}")
        err_mags.append(np.linalg.norm(x_est[:3] - r_site_ecef))
        est_lons.append(est_lon)
        est_lats.append(est_lat)
        well_spaced_epochs.append(chosen_epoch)
        num_satellites.append(len(visible_sats))
        
        #Store values to create DOP evolution plots
        gdop_epochs.append(GDOP)
        pdops_epochs.append(PDOP)
        hdop_epochs.append(HDOP)
        vdop_epochs.append(VDOP)
        tdop_epochs.append(TDOP)

    psuedo_predict_stats = {
        "err_mags": np.array(err_mags),
        "est_lons": np.array(est_lons),
        "est_lats": np.array(est_lats),
        "measured_epochs": np.array(well_spaced_epochs),
        "num_satellites": np.array(num_satellites),
        "gdops": np.array(gdop_epochs),
        "pdops": np.array(pdops_epochs),
        "hdops": np.array(hdop_epochs),
        "vdops": np.array(vdop_epochs),
        "tdops": np.array(tdop_epochs)
    }

    return psuedo_predict_stats

def GNSS_jacobian(gnss_measurements, x_est):
    """Correct GNSS Jacobian following the lecture slides approach."""
    N = len(gnss_measurements)
    x, y, z, cb = x_est
    jacobian = np.empty((N, 4))
    
    for i, (sat_ecef, _) in enumerate(gnss_measurements):
        X_sat, Y_sat, Z_sat = sat_ecef
        
        # Calculate geometric range
        rho = np.sqrt((X_sat - x)**2 + (Y_sat - y)**2 + (Z_sat - z)**2)
        
        # GNSS Jacobian (note the NEGATIVE signs - from slides page 70)
        jacobian[i, 0] = -(X_sat - x) / rho  # ∂ρ/∂x
        jacobian[i, 1] = -(Y_sat - y) / rho  # ∂ρ/∂y  
        jacobian[i, 2] = -(Z_sat - z) / rho  # ∂ρ/∂z
        jacobian[i, 3] = 1                   # ∂ρ/∂cb = 1 (from slides)
    
    return jacobian

def GNSS_measurement_model(gnss_measurements, 
                           x_est):
    """Correct GNSS measurement model."""
    N = len(gnss_measurements)
    pseudorange_pred = np.empty(N)
    x_ecef = x_est[:3]
    clock_bias = x_est[3]  # Clock bias in meters
    
    for i, (sat_ecef, _) in enumerate(gnss_measurements):
        # Calculate geometric range
        geometric_range = np.linalg.norm(sat_ecef - x_ecef)

        # Predicted pseudorange = geometric range + clock bias
        pseudorange_pred[i] = geometric_range + clock_bias
    
    return pseudorange_pred


def DOP(
    H : np.ndarray
):
    V = np.linalg.inv(H.T @  H)
    
    Vx = V[0][0]
    Vy = V[1][1]
    Vz = V[2][2]
    Vt = V[3][3]
    
    GDOP = np.sqrt(Vx + Vy + Vz + Vt)
    PDOP = np.sqrt(Vx + Vy + Vz)
    HDOP = np.sqrt(Vx + Vy)
    VDOP = np.sqrt(Vz)
    TDOP = np.sqrt(Vt)
    
    print(f"\n\
            GDOP: {GDOP:.3f}\n\
            PDOP: {PDOP:.3f}\n\
            HDOP: {HDOP:.3f}\n\
            VDOP: {VDOP:.3f}\n\
            TDOP: {TDOP:.3f}")
    
    return GDOP, PDOP, HDOP, VDOP, TDOP