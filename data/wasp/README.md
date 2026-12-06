# data/wasp: RxCADRE 2012 large burns on 6 m pass-arrival grids

Made by `experiments/wasp_prepare.py` from public USDA Forest Service Research Data Archive packages.
The source data "were collected using funding from the U.S. Government and can be used without
additional permissions or fees"; please cite them as below. Used by `experiments/v24_wasp.py` (design: `docs/design/v2.4-real.md`, sections 6 onwards).

| File | Burn | Date (UTC) | Fuel code | Grid | Passes |
|---|---|---|---|---|---|
| `wasp_L2G.npz` | L2G (grass) | 10 Nov 2012 | 101 (RxCADRE grass bed) | 314 × 314 | 20 |
| `wasp_L1G.npz` | L1G (grass) | 4 Nov 2012 | 101 | 540 × 540 | 28 |
| `wasp_L2F.npz` | L2F (longleaf pine with grass understory) | 11 Nov 2012 | 2 (Anderson timber–grass) | 302 × 302 | 51 |

## Contents of each file

- **Arrival:** `arr15`, `arr18`, `arr22`. The arrival pass index per 6 m cell, for thresholds of 1.5, 1.8 and 2.2 × the site's background median exitance. `nan` means never seen; `inf` means seen but never burned. The value is the median over sub-pixels, so it can be k + 0.5.
- **Masks:** `seen`, and `mask` (the burn polygon expanded by 15 m, intersected with `seen`).
- **Grid geometry:** `n`, `cell_m`, and `x0, ytop` (UTM 16N, NAD83, of the grid's top-left corner).
- **Pass times:** `tod`, in seconds of day UTC. Each is the mean GPS time of the mosaic's frames minus 16 s.
- **t0:** `k0`, the first pass at which ≥ 2 ha of the mask has burned.
- **Polygon and terrain:** `polygon`, and `elev` (ground height).
- **Ignitions:**
  - `ign_xy`, `ign_t`, `ign_run`: ATV ignition points, local coordinates (east, north) relative to `(x0, ytop)`, with UTC time in seconds of day and run number.
  - L2F run 3 is interpolated along its track from six time-stamped notes.
  - L1G run 4 had no times. Each of its points gets the time of the first pass that shows burning within 6 m. Points outside the GPS time window of the other runs are dropped by the loader.
- **Fuel and background:** `fuel`, `bg` (background median exitance, W/m²), `native_dx`.
- **Wind:** `wind_prior` and `wind_during`, each (speed m/s, from-direction °). They are CSU-MAPS 6.2 m vector means over the 10 min before t0 and from t0 to the last pass.

## Sources

- Hudak, A. T.; Bright, B. C.; Kremens, R. L.; Dickinson, M. B. 2016. RxCADRE 2011 and 2012: Wildfire
  Airborne Sensor Program long wave infrared calibrated image mosaics. Forest Service Research Data
  Archive. https://doi.org/10.2737/RDS-2016-0008
- Hudak, A. T.; Bright, B. C.; Kremens, R. L.; Dickinson, M. B. 2016. RxCADRE 2011 and 2012: Wildfire
  Airborne Sensor Program orthorectified and calibrated long wave infrared images (frame times used).
  Forest Service Research Data Archive. https://doi.org/10.2737/RDS-2016-0007
- Hudak, A. T.; Bright, B. C.; Williams, B. W.; Hiers, J. K. 2017. RxCADRE 2011 and 2012: Ignition data.
  Forest Service Research Data Archive. https://doi.org/10.2737/RDS-2017-0065
- Hudak, A. T.; Bright, B. C. 2014. RxCADRE 2008, 2011, and 2012: Burn blocks.
  Forest Service Research Data Archive. https://doi.org/10.2737/RDS-2014-0031
- Hudak, A. T.; Dickinson, M. B.; Rodriguez, A. J.; Bright, B. C. 2016. RxCADRE 2012: Instrument
  and infrared target survey locations and attributes. Forest Service Research Data Archive.
  https://doi.org/10.2737/RDS-2016-0014
- Seto, D.; Clements, C. B. 2015. RxCADRE 2012: CSU-MAPS background wind, temperature, RH, and
  pressure time series data. Forest Service Research Data Archive. https://doi.org/10.2737/RDS-2015-0027

Overview of the campaign: Ottmar, R.D. et al. (2016). Measurements, datasets and preliminary results from the RxCADRE project – 2008, 2011 and 2012. *International Journal of Wildland Fire* 25(1), 1–9. https://doi.org/10.1071/WF14161
