from datetime import date, timedelta

import A2_formulae as form

def day_of_year_to_day_month(year, day_of_year):
    """
    Converts a day of the year to the corresponding day and month for a given year.

    Args:
        year (int): The year (e.g., 2023).
        day_of_year (int): The day number of the year (1-366).

    Returns:
        tuple: A tuple containing the day (int) and month (int) of the year.
               Returns None if day_of_year is invalid for the given year.
    """

    # Create a date object for the first day of the specified year
    start_of_year = date(year, 1, 1)

    # Add (day_of_year - 1) days to get the target date
    target_date = start_of_year + timedelta(days=day_of_year - 1)

    return target_date.day, target_date.month

def extract_epoch_from_tle(line1: str):
    """Extract epoch from TLE line 1"""
    epoch_str = line1[18:32].strip()
    year_str = epoch_str[:2]
    day_of_year = float(epoch_str[2:])
    
    # Convert 2-digit year to 4-digit (assuming 20xx)
    year = 2000 + int(year_str)
    
    return year, day_of_year

def deduce_tle_with_sync(file_name: str, satellites_info: list, reference_year: int = 2025, 
                        reference_month: int = 9, reference_day: int = 14, reference_hour: int = 12):
    """
    Extract TLE data and synchronize all satellites to reference epoch
    satellites_info: list of (name, line1_index, line2_index) tuples
    """
    
    with open(file_name, 'r', encoding="utf-8") as f:
        lines = f.readlines()
    
    # Calculate reference Julian Date
    ref_jd = form.utc_to_jd(reference_year, reference_month, reference_day, reference_hour)
    
    synchronized_satellites = []
    
    for name, line1_idx, line2_idx in satellites_info:
        line1 = lines[line1_idx].strip()
        line2 = lines[line2_idx].strip()
        line2_split = line2.split()
        
        # Extract orbital parameters
        inclination = float(line2_split[2])
        raan = float(line2_split[3])
        eccentricity = float('0.' + line2_split[4])
        arg_perigee = float(line2_split[5])
        mean_anomaly = float(line2_split[6])
        mean_motion = float(line2_split[7])
        
        # Extract and convert epoch
        sat_year, sat_day_of_year = extract_epoch_from_tle(line1)
        sat_month, sat_day = day_of_year_to_day_month(sat_year, sat_day_of_year)
        sat_jd = form.utc_to_jd(sat_year, sat_month, sat_day)
    
        # Calculate time difference in days
        dt_days = ref_jd - sat_jd
        
        # Propagate mean anomaly to reference time
        synchronized_mean_anomaly = form.propagate_mean_anomaly(mean_anomaly, mean_motion, dt_days)
        
        print(f"\033[4mSatellite {name}:\033[0m")
        print(f"Original epoch: Year {sat_year}, Day {sat_day_of_year:.6f}")
        print(f"Time difference: {dt_days:.6f} days")
        print(f"Original Mean Anomaly: {mean_anomaly:.3f}°")
        print(f"Synchronized Mean Anomaly: {synchronized_mean_anomaly:.3f}°")
        print(f"Inclination: {inclination:.4f}°")
        print(f"RAAN: {raan:.4f}°")
        print(f"Eccentricity: {eccentricity:.6f}")
        print()
        
        synchronized_satellites.append({
            'name': name,
            'inclination': inclination,
            'raan': raan,
            'eccentricity': eccentricity,
            'arg_perigee': arg_perigee,
            'mean_anomaly': synchronized_mean_anomaly,
            'mean_motion': mean_motion,
            'epoch_jd': ref_jd
        })
    
    return synchronized_satellites