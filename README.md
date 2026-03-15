Freeze–Thaw Potential Index (FTPI) Analysis Using SMAP Data

This repository contains Python scripts used to analyze freeze–thaw related ground damage events using NASA SMAP Level-4 soil moisture and subsurface temperature data.

The workflow computes the Freeze–Thaw Potential Index (FTPI) and evaluates precursor signals before damage events using time-series analysis.

Data

SMAP Level-4 data are available from NASA Earthdata
https://earthdata.nasa.gov

The scripts download the required data automatically.

Requirements

Python packages:

numpy
pandas
matplotlib
earthaccess
h5py
pyproj
pytz
openpyxl

Workflow

Download SMAP data

python download_SMAP.py

Plot SMAP time series

python timeseries.py

Generate FTPI time series

python FTPI_timeseries.py

Rank FTPI combinations

python FTPI_rank.py

Compute FTPI metrics

python analysis.py
