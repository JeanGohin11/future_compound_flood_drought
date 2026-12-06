"""Sensitivity test: re-identify droughts with a strict soil-moisture drought definition.

The original definition flags soil-moisture drought where soilmoist <= monthly 15th percentile. Where soil moisture
is pinned at one value (e.g. a full or frozen layer) for >15% of a month's days, that value IS the 15th percentile,
so every such day is flagged as drought with a deficit of exactly 0. Here soil-moisture drought is restricted to
days with a strictly negative deficit (soilmoist < threshold), after which the merged drought (hydrological OR
soil-moisture) and the 30-day minimum duration are rebuilt exactly as in
droughts_and_floods_extraction/drought_flood_identification_historical.py.

The rebuild is exact from the published flood-drought files: every new merged drought run is contained in an old
run (which was >= 30 days and therefore kept), so no data masked out in those files is needed.

Inputs:  Data/historical_flood_drought_dis>100.nc, Data/{ssp}_drought_flood_dis>100.nc
Outputs: Data/{scenario}_flood_drought_strictSMD.nc (variables used by severity_components.py)
"""

import os

import dask
import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar
from scipy.ndimage import label

files = {"historical": "Data/historical_flood_drought_dis>100.nc",
         "ssp126": "Data/ssp126_drought_flood_dis>100.nc",
         "ssp370": "Data/ssp370_drought_flood_dis>100.nc"}
CHUNKS = {"time": -1, "lat": 50, "lon": 50}
NUM_WORKERS = int(os.environ.get("SEVCOMP_WORKERS", 4))
KEEP = ["dis_extremes", "volume_deficit", "soil_drought", "soilmoist_deficit", "drought"]


def remove_short_droughts(drought, min_duration=30):
    """Same logic as remove_short_droughts in the extraction scripts, on a 1-D array (1 = drought, NaN otherwise)."""
    labeled, _ = label(drought == 1)
    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_duration
    keep[0] = False  # background label
    return np.where(keep[labeled], np.float32(1), np.float32(np.nan))


def strict_dataset(path):
    if not os.path.exists(path):  # '>' is not allowed in Windows filenames
        path = path.replace(">", "_")
    ds = xr.open_dataset(path)[KEEP]
    subset = os.environ.get("SEVCOMP_SUBSET")  # e.g. "115:135,528:548" (lat, lon index slices), for testing
    if subset:
        lat_sl, lon_sl = [slice(*map(int, s.split(":"))) for s in subset.split(",")]
        ds = ds.isel(lat=lat_sl, lon=lon_sl)
    ds = ds.chunk(CHUNKS)

    hydro = ds["dis_extremes"] == 1
    flood = ds["dis_extremes"] == 2
    soil_strict = (ds["soil_drought"] == 1) & (ds["soilmoist_deficit"] < 0)

    merged = xr.where(hydro | soil_strict, np.float32(1), np.float32(np.nan))
    drought = xr.apply_ufunc(remove_short_droughts, merged,
                             input_core_dims=[["time"]], output_core_dims=[["time"]],
                             vectorize=True, dask="parallelized", output_dtypes=[np.float32])
    in_drought = drought == 1

    out = xr.Dataset({
        "drought": drought,
        # hydrological-drought days outside the new merged droughts are removed; floods are kept
        "dis_extremes": xr.where(flood | (hydro & in_drought), ds["dis_extremes"], np.nan).astype(np.float32),
        "volume_deficit": xr.where(flood | (hydro & in_drought), ds["volume_deficit"], np.nan).astype(np.float32),
        "soil_drought": xr.where(soil_strict & in_drought, np.float32(1), np.float32(np.nan)),
        "soilmoist_deficit": xr.where(soil_strict & in_drought, ds["soilmoist_deficit"], np.nan).astype(np.float32),
    })
    out.attrs["description"] = ("Flood-drought events re-identified with a strict soil-moisture drought definition "
                                "(soilmoist_deficit < 0; tied days at the threshold excluded). See "
                                "Data_analysis/strict_smd_reidentification.py.")
    return out


if __name__ == "__main__":
    for scenario in os.environ.get("SEVCOMP_SCENARIOS", "historical,ssp370").split(","):
        print(f"Re-identifying {scenario} with strict soil-moisture droughts...")
        out = strict_dataset(files[scenario])
        encoding = {v: {"zlib": True, "complevel": 4} for v in out.data_vars}
        with ProgressBar(), dask.config.set(scheduler="threads", num_workers=NUM_WORKERS):
            out.to_netcdf(f"Data/{scenario}_flood_drought_strictSMD.nc", encoding=encoding)
