"""Disaggregated severity components of every CFD event (reviewer response on the ECSI construction).

For each compound flood-drought (CFD) event this script stores the three severity components that enter
the ECSI separately: the non-exceedance probability of the flood volume (P_F), of the hydrological-drought
cumulative deficit (P_HD) and of the soil-moisture-drought cumulative deficit (P_SMD), together with the
transition lag. Events are selected exactly as in `compute_ECSI` (severity.py), so the original ECSI can be
recomputed from these components, and alternative drought aggregations can be tested
(see severity_components_summary.py).

Absent drought components are stored as NaN (not 0, as in compute_ECSI), so that "no hydrological drought
in the merged drought event" can be distinguished from a low severity. A non-NaN `lag_*` marks a real event.

Outputs: Data/{scenario}_severity_components.nc
"""

import os

import dask
import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar

MAX_EVENTS = 1500  # same padding/truncation length as severity.py
CHUNKS = {"time": -1, "lat": 50, "lon": 50}  # smaller than severity.py to fit in laptop memory
NUM_WORKERS = int(os.environ.get("SEVCOMP_WORKERS", 4))
EVENT_TYPES = ["DtoF", "FtoD", "D&F"]
COMPONENTS = ["lag", "P_F", "P_HD", "P_SMD", "SMD_zero_frac"]

files = {"historical": "Data/historical_flood_drought_dis>100.nc",
         "ssp126": "Data/ssp126_drought_flood_dis>100.nc",
         "ssp370": "Data/ssp370_drought_flood_dis>100.nc"}

# Input variant: "" = published flood-drought files; "strictSMD" = strict soil-moisture drought re-identification
# (Data/{scenario}_flood_drought_strictSMD.nc, from strict_smd_reidentification.py)
VARIANT = os.environ.get("SEVCOMP_VARIANT", "")
if VARIANT:
    files = {s: f"Data/{s}_flood_drought_{VARIANT}.nc" for s in files}
TAG = f"_{VARIANT}" if VARIANT else ""

# Optional spatial subset for testing, e.g. SEVCOMP_SUBSET="200:260,300:360" (lat slice, lon slice as indices)
SUBSET = os.environ.get("SEVCOMP_SUBSET")


# ---------------------------------------------------------------------------------------------------------
# Copied unchanged from severity.py (importing severity.py would execute its whole pipeline)
# ---------------------------------------------------------------------------------------------------------
def compute_event_properties(data, merged_starts, merged_ends):
    """Compute cumulative volumes/deficits of floods droughts and store at the indices of occurrences of floods and droughts"""
    cum_values = np.full_like(data, np.nan)
    max_values = np.full_like(data, np.nan)

    starts = np.where(merged_starts)[0]
    ends = np.where(merged_ends)[0]
    assert len(starts) == len(ends), "Mismatched event boundaries!"
    assert all(s <= e for s, e in zip(starts, ends)), "Invalid event ordering!"

    for start_idx, end_idx in zip(starts, ends):
        event_data = data[start_idx:end_idx+1]
        valid_data = event_data[np.isfinite(event_data)]
        if valid_data.size == 0:
            continue
        cum_values[start_idx:end_idx+1] = np.nansum(valid_data)
        max_values[start_idx:end_idx+1] = np.nanmax(valid_data)

    return cum_values, max_values


def compute_exceedance_probabilities(historical_severity, current_severity):
    """Compute non-exceedance probabilities based on historical data."""
    current_severity = np.abs(current_severity)
    historical_severity = np.abs(historical_severity)

    valid_mask = ~np.isnan(current_severity)
    valid_severities = current_severity[valid_mask]

    historical_non_nan = historical_severity[~np.isnan(historical_severity)]
    if len(historical_non_nan) == 0:
        return np.full_like(current_severity, np.nan)

    sorted_severities = np.sort(historical_non_nan)
    ecdf_values = np.arange(1, len(sorted_severities) + 1) / len(sorted_severities)

    if valid_severities.size == 0:
        return np.full_like(current_severity, np.nan)

    unique_severities = np.unique(valid_severities)
    unique_indices = np.searchsorted(sorted_severities, unique_severities, side='right')
    max_idx = len(ecdf_values) - 1 if len(ecdf_values) > 0 else 0
    unique_indices = np.clip(unique_indices, 0, max_idx)
    unique_probs = ecdf_values[unique_indices]

    severity_to_prob = dict(zip(unique_severities, unique_probs))
    non_exceedance_probs = np.full_like(current_severity, np.nan)
    non_exceedance_probs[valid_mask] = [severity_to_prob.get(val, np.nan) for val in valid_severities]

    return non_exceedance_probs


# ---------------------------------------------------------------------------------------------------------
# New: per-event components, with the same event selection as compute_ECSI in severity.py
# ---------------------------------------------------------------------------------------------------------
def extract_components(sim_start, events1, events2, p_flood, p_hd, p_smd, smd_zero_frac, mode):
    """Return padded arrays (lag, P_F, P_HD, P_SMD, SMD_zero_frac) for all events of one CFD type in one grid cell.

    mode="DtoF": events1 = drought ends,   events2 = flood starts; floods 1-182 days after the drought end.
    mode="FtoD": events1 = drought starts, events2 = flood ends;   floods 1-182 days before the drought start.
    mode="D&F":  events1 = drought starts, events2 = flood starts; indices where a simultaneous event starts
                 together with a drought or flood start (identical to compute_ECSI).
    Lags are in days (index differences of the continuous daily series).
    SMD_zero_frac: fraction of the merged drought's soil-drought days whose soil-moisture deficit is exactly 0
    (soil moisture tied with the threshold), a diagnostic for spurious soil-moisture droughts.
    """
    lags, pf, phd, psmd, zf = [], [], [], [], []

    if mode in ("DtoF", "FtoD"):
        drought_indices = np.where(events1)[0]
        flood_indices = np.where(events2)[0]
        for d in drought_indices:
            if mode == "DtoF":
                valid = flood_indices[(flood_indices > d) & (flood_indices <= d + 182)]
                tds = valid - d
            else:
                valid = flood_indices[(flood_indices < d) & (flood_indices >= d - 182)]
                tds = d - valid
            if valid.size == 0:
                continue
            lags.extend(tds.tolist())
            pf.extend(p_flood[valid].tolist())
            phd.extend([p_hd[d]] * valid.size)
            psmd.extend([p_smd[d]] * valid.size)
            zf.extend([smd_zero_frac[d]] * valid.size)

    elif mode == "D&F":
        valid = np.where((events1 | events2) & sim_start)[0]
        lags.extend([0.0] * valid.size)
        pf.extend(p_flood[valid].tolist())
        phd.extend(p_hd[valid].tolist())
        psmd.extend(p_smd[valid].tolist())
        zf.extend(smd_zero_frac[valid].tolist())

    out = []
    for values in (lags, pf, phd, psmd, zf):
        padded = np.full(MAX_EVENTS, np.nan, dtype=np.float32)
        n = min(len(values), MAX_EVENTS)
        if n > 0:
            padded[:n] = np.asarray(values[:n], dtype=np.float32)
        out.append(padded)
    return tuple(out)


def _event_props(deficit, starts, ends):
    return xr.apply_ufunc(compute_event_properties, deficit, starts, ends,
                          input_core_dims=[["time"], ["time"], ["time"]],
                          output_core_dims=[["time"], ["time"]],
                          vectorize=True, dask="parallelized",
                          output_dtypes=[np.float64, np.float64])[0]  # cumulative values only


def _probs(reference, current, ref_dim):
    return xr.apply_ufunc(compute_exceedance_probabilities, reference, current,
                          input_core_dims=[[ref_dim], ["time"]],
                          output_core_dims=[["time"]],
                          vectorize=True, dask="parallelized",
                          output_dtypes=[np.float64])


def process(scenario, path, historical_cum=None):
    """Compute and write the event components for one scenario.

    historical_cum: dict of historical cumulative arrays (dim `time_historical`) used as ECDF reference for
    future scenarios. Returns the dict of this scenario's cumulative arrays (renamed to `time_historical`).
    """
    print(f"Processing {scenario}...")
    if not os.path.exists(path):  # '>' is not allowed in Windows filenames
        path = path.replace(">", "_")
    array = xr.open_dataset(path)
    if SUBSET:
        lat_sl, lon_sl = [slice(*map(int, s.split(":"))) for s in SUBSET.split(",")]
        array = array.isel(lat=lat_sl, lon=lon_sl)
    array = array.chunk(CHUNKS)

    # Same deficit sign conditions as severity.py (strict for historical, non-strict for the futures)
    if scenario == "historical":
        soil_deficit = xr.where(array["soilmoist_deficit"] < 0, array["soilmoist_deficit"], np.nan)
        hydro_deficit = xr.where(array["volume_deficit"] < 0, array["volume_deficit"], np.nan)
        flood_volume = xr.where(array["volume_deficit"] > 0, array["volume_deficit"], np.nan)
    else:
        soil_deficit = xr.where(array["soilmoist_deficit"] <= 0, array["soilmoist_deficit"], np.nan)
        hydro_deficit = xr.where(array["volume_deficit"] <= 0, array["volume_deficit"], np.nan)
        flood_volume = xr.where(array["volume_deficit"] >= 0, array["volume_deficit"], np.nan)

    drought_end = (array["drought"] == 1) & (array["drought"].shift(time=-1) != 1)
    drought_start = (array["drought"] == 1) & (array["drought"].shift(time=1) != 1)
    flood_end = (array["dis_extremes"] == 2) & (array["dis_extremes"].shift(time=-1) != 2)
    flood_start = (array["dis_extremes"] == 2) & (array["dis_extremes"].shift(time=1) != 2)
    simultaneous_events = (array["dis_extremes"] == 2) & (array["soil_drought"] == 1)
    sim_start = simultaneous_events & (~simultaneous_events.shift(time=1, fill_value=False))

    # Cumulative deficits over the MERGED drought events (hydrological OR soil moisture) and flood volumes
    cum = {"SMD": _event_props(soil_deficit, drought_start, drought_end),
           "HD": _event_props(hydro_deficit, drought_start, drought_end),
           "F": _event_props(flood_volume, flood_start, flood_end)}

    # Share of zero-deficit days among the soil-drought days of each merged drought event
    smd_days = array["soilmoist_deficit"].notnull()
    n_zero = _event_props(xr.where(smd_days, (array["soilmoist_deficit"] == 0).astype(np.float64), np.nan),
                          drought_start, drought_end)
    n_smd = _event_props(xr.where(smd_days, 1.0, np.nan), drought_start, drought_end)
    smd_zero_frac = n_zero / n_smd

    if historical_cum is None:  # historical: ECDF of its own values
        probs = {k: _probs(v, v, "time") for k, v in cum.items()}
    else:  # future: ECDF of the historical values
        probs = {k: _probs(historical_cum[k], v, "time_historical") for k, v in cum.items()}

    out = xr.Dataset(coords={"lat": array["lat"], "lon": array["lon"]})
    event_inputs = {"DtoF": (drought_end, flood_start),
                    "FtoD": (drought_start, flood_end),
                    "D&F": (drought_start, flood_start)}
    for event_type, (events1, events2) in event_inputs.items():
        results = xr.apply_ufunc(extract_components, sim_start, events1, events2,
                                 probs["F"], probs["HD"], probs["SMD"], smd_zero_frac,
                                 input_core_dims=[["time"]] * 7,
                                 output_core_dims=[["events_sev"]] * len(COMPONENTS),
                                 dask_gufunc_kwargs={"output_sizes": {"events_sev": MAX_EVENTS}},
                                 vectorize=True, dask="parallelized",
                                 kwargs={"mode": event_type},
                                 output_dtypes=[np.float32] * len(COMPONENTS))
        for comp, res in zip(COMPONENTS, results):
            out[f"{comp}_{event_type}"] = res

    out.attrs["description"] = ("Per-event severity components of CFD events. P_* are non-exceedance probabilities "
                                "(historical ECDF) of flood volume (F), hydrological-drought deficit (HD) and "
                                "soil-moisture-drought deficit (SMD) of the merged drought event. NaN P_HD/P_SMD = "
                                "component absent. lag in days (0 for D&F). SMD_zero_frac = share of zero-deficit "
                                "soil-drought days in the merged drought.")
    encoding = {var: {"zlib": True, "complevel": 4} for var in out.data_vars}
    suffix = "_subset" if SUBSET else ""
    with ProgressBar(), dask.config.set(scheduler="threads", num_workers=NUM_WORKERS):
        out.to_netcdf(f"Data/{scenario}_severity_components{TAG}{suffix}.nc", encoding=encoding)

    return {k: v.rename({"time": "time_historical"}) for k, v in cum.items()}


if __name__ == "__main__":
    historical_cum = process("historical", files["historical"])
    for scenario in os.environ.get("SEVCOMP_FUTURES", "ssp126,ssp370").split(","):
        try:
            process(scenario, files[scenario], historical_cum)
        except OSError as err:  # e.g. the truncated ssp126 file on Zenodo
            print(f"Skipping {scenario}: cannot read input ({err})")
