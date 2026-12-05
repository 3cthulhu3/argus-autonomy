# RxCADRE 2012 S-unit grids (derived data)

Rectified 1 m arrival-time grids for the small replicate grass burns S5, S8 and S9 of the
Prescribed Fire Combustion and Atmospheric Dynamics Research Experiment (RxCADRE), Eglin
Air Force Base, Florida, November 2012. Made by `experiments/rxcadre_prepare.py`; used by
`experiments/v24_real.py`. Design and status: `docs/design/v2.4-real.md`.

These files are derived from public data of the USDA Forest Service Research Data Archive.
The source data "were collected using funding from the U.S. Government and can be used
without additional permissions or fees". Please cite the sources below when using them.

## Contents of `rxcadre_<burn>.npz`

| key | meaning |
|---|---|
| `arr300`, `arr400`, `arr500` | first time (s from `t_origin_doy_s`) the boom LWIR exceeded 300 / 400 / 500 °C; `nan` not seen, `inf` seen but never above the threshold |
| `mask` | evaluation mask: burn polygon + 15 m, seen by the camera, total sigma <= 10 m |
| `sigma`, `sigma_fp`, `sigma_pose` | position error s.d. per cell (m): total, pixel footprint along the ray, camera pose (Monte Carlo) |
| `n`, `cell_m`, `x0`, `ytop` | grid size, 1 m cells, UTM 16N (NAD83) easting of the left edge and northing of the top edge |
| `polygon`, `ignition`, `boom` | burn polygon, surveyed ignition-line points and boom position, in grid coordinates (east, north from the top-left corner) |
| `elev` | ground plane fitted to the surveyed heights (m, ellipsoidal) |
| `wind_prior` | CSU-MAPS 6.2 m vector-mean wind over the 10 min before the record: speed (m/s), from-direction (deg) |
| `pose`, `pose_cov` | camera yaw, pitch, roll (deg) and their covariance |

S9's time origin is the first frame of its 0-500 °C record, which contains the first ~2 min
of fire; S5 and S8 start with the 300-1500 °C record.

## Camera poses

The camera is a pinhole (f = 772.5 px from the 45° lens) at the surveyed boom position,
25.9 m above a plane fitted to the surveyed ground heights.

- S9: fitted to the plot corners and firebreak lines visible before ignition; checked against a
  surveyed IR target, the surveyed ignition line and the micromet tower.
- S8: fitted to the burned area's side edges and the ignition line.
- S5: fitted to the surveyed ignition line.

For all three, 96-100 % of burned pixels fall inside the burn polygon expanded by 15 m.

## Sources

- O'Brien, J. J.; Loudermilk, E. L.; Hornsby, B. S. 2017. RxCADRE 2012: Spatially explicit high
  resolution thermal data from infrared thermography from boom lift in small burn units.
  Forest Service Research Data Archive. https://doi.org/10.2737/RDS-2017-0027
- Hudak, A. T.; Bright, B. C. 2014. RxCADRE 2008, 2011, and 2012: Burn blocks.
  Forest Service Research Data Archive. https://doi.org/10.2737/RDS-2014-0031
- Hudak, A. T.; Dickinson, M. B.; Rodriguez, A. J.; Bright, B. C. 2016. RxCADRE 2012: Instrument
  and infrared target survey locations and attributes. Forest Service Research Data Archive.
  https://doi.org/10.2737/RDS-2016-0014
- Seto, D.; Clements, C. B. 2015. RxCADRE 2012: CSU-MAPS background wind, temperature, RH, and
  pressure time series data. Forest Service Research Data Archive. https://doi.org/10.2737/RDS-2015-0027
- O'Brien, J. J. et al. 2016. High-resolution infrared thermography for capturing wildland fire
  behaviour: RxCADRE 2012. International Journal of Wildland Fire 25(1): 62-75.
