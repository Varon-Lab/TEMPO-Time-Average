LOCS = {
    'XAI_PP':        {'LAT': 34.9809316261756,   'LON': -90.03976114417924, 'FID': None,  'PFX': 'XP'},
    'NEW_MADRID':    {'LAT': 36.5147,            'LON': -89.5617,           'FID': 2167,  'PFX': 'NM'},
    'INTERMOUNTAIN': {'LAT': 39.5035,            'LON': -112.5811,          'FID': 6481,  'PFX': 'IM'},
    'Laramie_River': {'LAT': 42.1103,            'LON': -104.8828,          'FID': 6204,  'PFX': 'LR'},
    'COLSTRIP':      {'LAT': 45.8831,            'LON': -106.614,           'FID': 6076,  'PFX': 'CS'},
    'LIMESTONE':     {'LAT': 31.4219,            'LON': -96.2525,           'FID': 298,   'PFX': 'LS'},
    'FORT_MARTIN':   {'LAT': 39.7107,            'LON': -79.9275,           'FID': 3943,  'PFX': 'FM'},
    'WA_PARISH':     {'LAT': 29.4783,            'LON': -95.6358,           'FID': 3470,  'PFX': 'WP'},
    'LABADIE':       {'LAT': 38.5583,            'LON': -90.8361,           'FID': 2103,  'PFX': 'LB'},
    'NINEMILE_PT':   {'LAT': 29.9472,            'LON': -90.1458,           'FID': 1403,  'PFX': 'NP'},
    'SCHERER':       {'LAT': 33.0583,            'LON': -83.8072,           'FID': 6257,  'PFX': 'SC'},


    
    'ATL':           {'LAT': 33.63317798456059,  'LON': -84.43301570581093, 'FID': None,  'PFX': 'ATL'},
    'STARGATE':      {'LAT': 32.501439448057695, 'LON': -99.78911808370637, 'FID': None,  'PFX': 'SG'},
    'SPACEX_PAD':    {'LAT': 25.997199872699298, 'LON': -97.15631326442413, 'FID': None},
    'DATAONE_NJ':    {'LAT': 39.427517729364844, 'LON': -75.01685820156902, 'FID': None}
}

import glob, sys
import subprocess

def get_header_string(jobname, start, end, lat, lon, loc_name, fid):
    return f"""#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --job-name={jobname}
#SBATCH --output=jobs/out/{jobname}_%j.out
#SBATCH --error=jobs/out/{jobname}_%j.err
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=10GB

module load miniforge
conda activate nox_env_2

cd /home/kgauld/TEMPO-Time-Average/

python tempo_no2_scene_average_wind_rotated.py --lat {lat} --lon {lon} --start {start} --end {end} --wind-source pblh --radius-km 30 --name {loc_name} --facility-id {fid} --workers 4 --min-wind-speed 3 --hrrr-cache /orcd/data/dvaron/001/kgauld/HRRR --download-dir /orcd/data/dvaron/001/kgauld/TEMPO --cleanup-hrrr-grib
"""

dates = ['2024-12','2025-01','2025-02','2025-03',
         '2025-04','2025-05','2025-06','2025-07',
         '2025-08','2025-09','2025-10','2025-11',
         '2025-12','2026-01','2026-02','2026-03',
         '2026-04','2026-05','2026-06','2026-07','2026-08']

for loc_name in ('NEW_MADRID','INTERMOUNTAIN','Laramie_River', 'COLSTRIP', 'LIMESTONE', 'FORT_MARTIN','WA_PARISH','LABADIE','NINEMILE_PT','SCHERER'):
    loc_data = LOCS[loc_name]
    
    for i in range(len(dates)-1):
        jobname = f"{loc_data['PFX']}BL{dates[i]}-01-15"
        hstring = get_header_string(jobname, f"{dates[i]}-01", f"{dates[i]}-15", loc_data['LAT'], loc_data['LON'], loc_name, None)
        
        jobfn = f"jobs/{jobname}.sh"
        with open(jobfn, 'w') as f:
            f.write(hstring)
        
        result = subprocess.run(
            ["sbatch", f"jobs/{jobname}.sh"],
            capture_output=True,
            text=True,
            check=True
        )
        print(jobname,result.stdout)
        
        jobname = f"{loc_data['PFX']}BL{dates[i]}-15-01"
        hstring = get_header_string(jobname, f"{dates[i]}-15", f"{dates[i+1]}-01", loc_data['LAT'], loc_data['LON'], loc_name, None)
        jobfn = f"jobs/{jobname}.sh"
        with open(jobfn, 'w') as f:
            f.write(hstring)
        
        result = subprocess.run(
            ["sbatch", f"jobs/{jobname}.sh"],
            capture_output=True,
            text=True,
            check=True
        )
        
        print(jobname,result.stdout)
