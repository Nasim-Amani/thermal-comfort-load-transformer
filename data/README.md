# Data

## Sources

- **Electricity load:** hourly load of Washington, D.C., 1 January 1987 – 31 January 1990 (27,048 hours), published in the public domain by the University of Washington, Seattle.
- **Meteorology:** hourly temperature, relative humidity and wind speed for the same location (38.9072° N, 77.0369° W) and period, from the NASA Prediction of Worldwide Energy Resources (POWER) project: <https://power.larc.nasa.gov/>.

Three isolated zero-load values in the raw load series (0.011% of the data) were replaced by linear interpolation.

## Expected file

`data/all_features_clean_updated.csv`, one row per hour, with these columns:

| Column | Description | Unit |
|---|---|---|
| `DateTime` | timestamp of the hour | — |
| `Load` | electricity load | MW |
| `Temperature` | air temperature (T) | °C |
| `Relative Humidity` | relative humidity (RH) | % |
| `Wind Speed` | wind speed (WS) | m/s |
| `DI_temp` | Discomfort Index (Eq. 17 in the paper) | — |
| `WC_temp` | Wind Chill Index (Eq. 18 in the paper) | — |

The harmonic calendar features are computed by the code (`src/data.py`) and are not stored in the file.
