
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as mpatches

import A2_computation as comp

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

def plot_estimated_receiver(clean_est_lons, clean_est_lats,
                            noisy_est_lons, noisy_est_lats, 
                            gs_lon_deg, gs_lat_deg):
    
    # Create figure with better styling
    fig, ax = plt.subplots(figsize=(10, 10))

    # Calculate statistics for better axis limits
    all_lons = np.concatenate([clean_est_lons, noisy_est_lons, [gs_lon_deg]])
    all_lats = np.concatenate([clean_est_lats, noisy_est_lats, [gs_lat_deg]])

    lon_center = np.mean(all_lons)
    lat_center = np.mean(all_lats)
    lon_range = np.ptp(all_lons)  # peak-to-peak range
    lat_range = np.ptp(all_lats)

    # Add some padding (2% extra on each side)
    padding = 0.2
    lon_margin = lon_range * padding
    lat_margin = lat_range * padding

    ax.set_xlim(lon_center - lon_range/2 - lon_margin, 
                lon_center + lon_range/2 + lon_margin)
    ax.set_ylim(lat_center - lat_range/2 - lat_margin, 
                lat_center + lat_range/2 + lat_margin)

    # Plot estimated positions with better styling
    ax.scatter(clean_est_lons, clean_est_lats, 
                            c='dodgerblue', s=30, alpha=0.7, 
                            edgecolors='navy', linewidth=0.5,
                            label="Clean Estimates")

    ax.scatter(noisy_est_lons, noisy_est_lats, 
                            c='lightcoral', s=30, alpha=0.7, 
                            edgecolors='darkred', linewidth=0.5,
                            label="Noisy Estimates")

    # Plot true location with distinctive marker
    ax.scatter(gs_lon_deg, gs_lat_deg, 
                            c='gold', s=200, marker='*', 
                            edgecolors='black', linewidth=2,
                            label="True Station", zorder=5)

    # Add error statistics as text boxes
    clean_errors = np.array([np.sqrt((lon - gs_lon_deg)**2 + (lat - gs_lat_deg)**2) 
                            for lon, lat in zip(clean_est_lons, clean_est_lats)])
    noisy_errors = np.array([np.sqrt((lon - gs_lon_deg)**2 + (lat - gs_lat_deg)**2) 
                            for lon, lat in zip(noisy_est_lons, noisy_est_lats)])

    # Enhance grid and styling
    ax.grid(True, linestyle=':', alpha=0.6, color='gray')
    ax.set_axisbelow(True)

    # Better labels with units
    ax.set_xlabel("Longitude (degrees)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Latitude (degrees)", fontsize=12, fontweight='bold')

    # Title with more info
    plt.title("GNSS Receiver Position Estimates vs True Location\n" + 
            f"({len(clean_est_lons)} clean + {len(noisy_est_lons)} noisy estimates)", 
            fontsize=14, fontweight='bold', pad=20)

    # Enhanced legend
    legend_elements = [
        mpatches.Patch(color='dodgerblue', alpha=0.7, label='Clean Estimates'),
        mpatches.Patch(color='lightcoral', alpha=0.7, label='Noisy Estimates'),
        plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='gold', 
                markersize=15, markeredgecolor='black', markeredgewidth=2, 
                label='True Station'),
    ]

    ax.legend(handles=legend_elements, loc='best', 
            bbox_to_anchor=(0.98, 0.98), framealpha=0.9)
    
    ref_lat = np.deg2rad(gs_lat_deg)  # station latitude in radians
    lon_scale = np.cos(ref_lat)

    ax.set_aspect(lon_scale, adjustable='box')  
    
    # Tight layout for better spacing
    plt.tight_layout()
    plt.show()

    
    # Optional: Print numerical summary
    print(f"\nNumerical Summary:")
    print(f"True Station: ({gs_lon_deg:.6f}°, {gs_lat_deg:.6f}°)")
    print(f"\nClean Estimates:")
    print(f"  Lon: {np.mean(clean_est_lons):.6f}° ± {np.std(clean_est_lons):.6f}°")
    print(f"  Lat: {np.mean(clean_est_lats):.6f}° ± {np.std(clean_est_lats):.6f}°")
    print(f"  Mean Error: {np.mean(clean_errors)*1000:.1f} ± {np.std(clean_errors)*1000:.1f} m")
    print(f"\nNoisy Estimates:")
    print(f"  Lon: {np.mean(noisy_est_lons):.6f}° ± {np.std(noisy_est_lons):.6f}°")
    print(f"  Lat: {np.mean(noisy_est_lats):.6f}° ± {np.std(noisy_est_lats):.6f}°")
    print(f"  Mean Error: {np.mean(noisy_errors)*1000:.1f} ± {np.std(noisy_errors)*1000:.1f} m")
    
def plot_DOP_evolution(dop_results, times):
    """
    Create comprehensive DOP evolution plots with interpretation
    """
    
    fig = plt.figure(figsize=(16, 12))
    
    # Create subplot layout
    gs = fig.add_gridspec(3, 2, height_ratios=[2, 2, 1], hspace=0.3, wspace=0.3)
    
    # Main DOP evolution plot
    ax1 = fig.add_subplot(gs[0, :])

    error_times = times
    position_errors = dop_results["err_mags"]
    
    # Plot all DOP values
    ax1.plot(times, dop_results['gdops'], 'r-', linewidth=2, 
             label='GDOP (Geometric)', marker='o', markersize=4)
    ax1.plot(times, dop_results['pdops'], 'b-', linewidth=2, 
             label='PDOP (Position)', marker='s', markersize=4)
    ax1.plot(times, dop_results['hdops'], 'g-', linewidth=2, 
             label='HDOP (Horizontal)', marker='^', markersize=4)
    ax1.plot(times, dop_results['vdops'], 'm-', linewidth=2, 
             label='VDOP (Vertical)', marker='d', markersize=4)
    ax1.plot(times, dop_results['tdops'], 'orange', linewidth=2, 
             label='TDOP (Time)', marker='v', markersize=4)
    
    # Add DOP quality regions
    ax1.axhspan(0, 1, alpha=0.1, color='green', label='Excellent (< 1)')
    ax1.axhspan(1, 2, alpha=0.1, color='lightgreen', label='Good (1-2)')
    ax1.axhspan(2, 5, alpha=0.1, color='yellow', label='Moderate (2-5)')
    ax1.axhspan(5, 10, alpha=0.1, color='orange', label='Fair (5-10)')
    ax1.axhspan(10, 20, alpha=0.1, color='red', label='Poor (>10)')
    
    ax1.set_xlabel('Time (hours)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('DOP Value', fontsize=12, fontweight='bold')
    ax1.set_title('GNSS Dilution of Precision (DOP) Evolution Over Time', 
                  fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right', ncol=2)
    ax1.set_ylim(0, max(np.nanmax(dop_results['gdops']), 20))
    
    # Calculate statistics
    mean_gdop = np.nanmean(dop_results['gdops'])
    mean_pdop = np.nanmean(dop_results['pdops'])
    mean_hdop = np.nanmean(dop_results['hdops'])
    min_sats = np.min(dop_results['num_satellites'])
    max_sats = np.max(dop_results['num_satellites'])
    
    # Classify geometry quality periods
    excellent_periods = np.sum(dop_results['pdops'] < 4) / len(dop_results['pdops']) * 100
    poor_periods = np.sum(dop_results['pdops'] > 10) / len(dop_results['pdops']) * 100
    
    print(f"""
    KEY FINDINGS & INTERPRETATION:
    
    • Average DOP Values: GDOP={mean_gdop:.2f}, PDOP={mean_pdop:.2f}, HDOP={mean_hdop:.2f}
    • Satellite Count Range: {min_sats}-{max_sats} visible satellites
    • Geometry Quality: {excellent_periods:.1f}% excellent periods (PDOP<4), {poor_periods:.1f}% poor periods (PDOP>10)
    
    GEOMETRIC IMPACT ON ACCURACY:
    • When satellites are clustered → High DOP → Poor accuracy (errors amplified by factor of DOP)
    • When satellites are well-distributed → Low DOP → Good accuracy
    • Horizontal accuracy (HDOP) typically better than vertical (VDOP) due to satellite constellation geometry
    • Minimum 4 satellites needed for 3D position; 6+ satellites provide redundancy and better geometry
    """)
    
    plt.tight_layout()
    plt.show()

def plot_DOP_correlation_analysis(clean_results, noisy_results, clean_errors, noisy_errors, 
                                   clean_times, noisy_times):
    """
    Create detailed correlation analysis between DOP and positioning errors
    """
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Interpolate DOP values to match error measurement times
    if len(clean_errors) > 0:
        clean_hdop = clean_results['hdops']
        clean_pdop = clean_results['pdops']
    
    if len(noisy_errors) > 0:
        noisy_hdop = noisy_results['hdops']
        noisy_pdop = noisy_results['pdops']
    
    # HDOP vs Clean Errors
    if len(clean_errors) > 0:
        ax1.scatter(clean_pdop, clean_errors, c='blue', alpha=0.7, s=50, label='Clean')
        ax1.set_xlabel('PDOP')
        ax1.set_ylabel('Position Error (m)')
        ax1.set_title('PDOP vs Position Error (Clean)')
        ax1.grid(True, alpha=0.3)
    
    # HDOP vs Noisy Errors
    if len(noisy_errors) > 0:
        ax2.scatter(noisy_pdop, noisy_errors, c='red', alpha=0.7, s=50, label='Noisy')
        ax2.set_xlabel('PDOP')
        ax2.set_ylabel('Position Error (m)')
        ax2.set_title('PDOP vs Position Error (Noisy)')
        ax2.grid(True, alpha=0.3)
    
    # Error amplification factor
    if len(clean_errors) > 0 and len(noisy_errors) > 0:
        amplification = np.array(noisy_errors) / np.array(clean_errors)
        combined_pdop = (clean_pdop + noisy_pdop) / 2
        
        ax3.scatter(combined_pdop, amplification, c='purple', alpha=0.7, s=50)
        ax3.axhline(y=1, color='black', linestyle='--', alpha=0.5)
        ax3.set_xlabel('PDOP')
        ax3.set_ylabel('Noise Amplification Factor')
        ax3.set_title('PDOP Effect on Noise Amplification')
        ax3.grid(True, alpha=0.3)
    
    # Time series comparison
    ax4.plot(clean_times, clean_pdop, 'g-', 
             linewidth=2, label='HDOP')
    
    if len(clean_errors) > 0:
        ax4_twin = ax4.twinx()
        ax4_twin.scatter(clean_times, clean_errors, c='blue', alpha=0.7, 
                        s=30, label='Clean Errors')
        if len(noisy_errors) > 0:
            ax4_twin.scatter(noisy_times, noisy_errors, c='red', alpha=0.7, 
                            s=30, label='Noisy Errors')
        ax4_twin.set_ylabel('Position Error (m)', color='red')
    
    ax4.set_xlabel('Time (hours)')
    ax4.set_ylabel('PDOP', color='green')
    ax4.set_title('PDOP and Errors vs Time')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()