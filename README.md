# TEMPO-Time-Average

Code and data for estimating NOx emissions from TEMPO NO₂ observations. This code is used for the paper "Quantifying AI data center nitrogen oxide (NOx) emissions from space" by Kevin D. Gauld, Daniel J. Varon, Nicholas Balasus, and Daniel H. Cusworth.
## Setup

```bash
conda env create -f environment.yml && conda activate tempo-time-average
```

## Rebuild the data from scratch

```bash
python run_avgs.py --run                                    # TEMPO averages (needs NASA Earthdata login)
python backfill_cems.py --dir tempo_output                  # adds EPA CAMPD emissions (needs CAMPD_API_KEY)
python compute_erates.py --out tempo_output/erates_pbl_layer
```
## Reproduce the figures

The processed data is in `tempo_output/`. Run `Figure1.ipynb`, `Figure2.ipynb` and `Figure3.ipynb`; each one saves its figure to `FIGURES/`.
## Data sources

TEMPO NO₂ L2 V04 (NASA), HRRR (NOAA), EPA CAMPD, ESA WorldCover 2021.
