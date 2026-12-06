"""Summary of the disaggregated CFD severity components and robustness of the ECSI ranking.

Reads Data/{scenario}_severity_components.nc (from severity_components.py) and writes CSV tables to Data/:
  1. sevcomp_makeup.csv      drought makeup of each CFD type (SMD only / HD only / both)
  2. sevcomp_components.csv  mean/median of P_F, P_HD, P_SMD (only where present), per type and transition class
  3. sevcomp_ecsi_variants.csv  mean/median ECSI per type under three drought aggregations + ranking
  4. sevcomp_like_for_like.csv  ECSI per type within each drought-makeup group
  5. sevcomp_smd_ties*.csv   share of events whose soil-moisture drought consists mostly of zero-deficit days

ECSI variants (flood term F = P_F; ECSI = sqrt((D^2 + F^2) / 2) in all cases):
  original : D = sqrt((HD^2 + SMD^2) / 2), absent component = 0 (as in severity.py)
  max      : D = max(HD, SMD)
  present  : D = RMS of the drought components that are present
"""

import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

SCENARIOS = ["historical", "ssp126", "ssp370"]
EVENT_TYPES = ["D&F", "DtoF", "FtoD"]
SUFFIX = "_subset" if os.environ.get("SEVCOMP_SUBSET") else ""
VARIANT = os.environ.get("SEVCOMP_VARIANT", "")  # "" or "strictSMD"
TAG = f"_{VARIANT}" if VARIANT else ""
OUT_DIR = "Data"
LAT_BLOCK = 30
TIE_THRESHOLD = 0.5  # event flagged when >50% of its soil-drought days have a soil-moisture deficit of exactly 0


def load_events(scenario, tag=None):
    """Flatten one scenario's padded event arrays into a DataFrame (one row per event)."""
    tag = TAG if tag is None else tag
    full = xr.open_dataset(f"Data/{scenario}_severity_components{tag}{SUFFIX}.nc")
    frames = []
    # read in latitude blocks: each full variable is ~1.5 GB in memory
    for i0 in range(0, full.sizes["lat"], LAT_BLOCK):
        ds = full.isel(lat=slice(i0, i0 + LAT_BLOCK))
        frames.extend(_events_from_block(ds, scenario))
    full.close()
    return pd.concat(frames, ignore_index=True)


def _events_from_block(ds, scenario):
    frames = []
    for event_type in EVENT_TYPES:
        lag_da = ds[f"lag_{event_type}"].transpose("lat", "lon", "events_sev")
        lag = lag_da.values.ravel()
        valid = ~np.isnan(lag)
        lat, lon = xr.broadcast(lag_da["lat"], lag_da["lon"], lag_da)[:2]
        get = lambda name: ds[f"{name}_{event_type}"].transpose("lat", "lon", "events_sev").values.ravel()[valid]
        frames.append(pd.DataFrame({
            "scenario": scenario,
            "type": event_type,
            "lat": lat.transpose("lat", "lon", "events_sev").values.ravel()[valid].astype(np.float32),
            "lon": lon.transpose("lat", "lon", "events_sev").values.ravel()[valid].astype(np.float32),
            "lag": lag[valid],
            "P_F": get("P_F"),
            "P_HD": get("P_HD"),
            "P_SMD": get("P_SMD"),
            "SMD_zero_frac": get("SMD_zero_frac"),
        }))
    return frames


def add_derived(df):
    hd_present = df["P_HD"].notna()
    smd_present = df["P_SMD"].notna()
    df["makeup"] = np.select([hd_present & smd_present, smd_present, hd_present],
                             ["both", "SMD only", "HD only"], default="none")
    df["smd_tied"] = df["SMD_zero_frac"].fillna(0).to_numpy() > TIE_THRESHOLD
    df["lag_class"] =pd.cut(df["lag"], bins=[-1, 0, 30, 90, 182],
                             labels=["concurrent", "abrupt", "rapid", "slow"])

    hd0 = df["P_HD"].fillna(0).to_numpy(np.float64)
    smd0 = df["P_SMD"].fillna(0).to_numpy(np.float64)
    n_present = hd_present.to_numpy().astype(int) + smd_present.to_numpy().astype(int)
    f = df["P_F"].fillna(0).to_numpy(np.float64)

    drought = {
        "original": np.sqrt((hd0**2 + smd0**2) / 2),
        "max": np.maximum(hd0, smd0),
        "present": np.sqrt((hd0**2 + smd0**2) / np.where(n_present > 0, n_present, np.nan)),
    }
    for name, d in drought.items():
        df[f"ECSI_{name}"] = np.sqrt((d**2 + f**2) / 2)
    return df


def ranking(means):
    """'DtoF > FtoD > D&F' style string from a Series indexed by event type."""
    return " > ".join(means.sort_values(ascending=False).index)


def main():
    scenarios = os.environ.get("SEVCOMP_SCENARIOS", ",".join(SCENARIOS)).split(",")
    df = pd.concat([load_events(s) for s in scenarios
                    if os.path.exists(f"Data/{s}_severity_components{TAG}{SUFFIX}.nc")], ignore_index=True)
    if df.empty:
        sys.exit("No component files found in Data/.")
    df = add_derived(df)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    # Sanity checks
    n_none = (df["makeup"] == "none").sum()
    n_df_no_smd = ((df["type"] == "D&F") & df["P_SMD"].isna()).sum()
    print(f"Events without any drought component: {n_none}; D&F events without SMD component: {n_df_no_smd}\n")

    # 1. Drought makeup
    makeup = (df.groupby(["scenario", "type"])["makeup"].value_counts(normalize=True)
                .mul(100).round(1).unstack(fill_value=0))
    makeup["n_events"] = df.groupby(["scenario", "type"]).size()
    print("=== 1. Drought makeup of CFD events (% of events) ===\n", makeup, "\n")
    makeup.to_csv(f"{OUT_DIR}/sevcomp_makeup{TAG}{SUFFIX}.csv")

    # 2. Component statistics (only where present), per type and per transition class
    comps = ["P_F", "P_HD", "P_SMD"]
    by_type = df.groupby(["scenario", "type"])[comps].agg(["mean", "median"])
    by_class = df.groupby(["scenario", "type", "lag_class"], observed=True)[comps].agg(["mean", "median"])
    print("=== 2. Severity components (non-exceedance probabilities, present components only) ===\n",
          by_type.round(3), "\n")
    print(by_class.round(3), "\n")
    pd.concat({"all": by_type, "by_class": by_class.reset_index("lag_class")}).to_csv(
        f"{OUT_DIR}/sevcomp_components{TAG}{SUFFIX}.csv")

    # 3. ECSI variants and ranking, for all events and without events whose soil-moisture drought is mostly
    #    zero-deficit days (soil moisture tied with the threshold, see section 5)
    variants = ["ECSI_original", "ECSI_max", "ECSI_present"]
    ecsi = df.groupby(["scenario", "type"])[variants].agg(["mean", "median"])
    print("=== 3. ECSI under alternative drought aggregations ===\n", ecsi.round(3), "\n")
    rank_rows = []
    for subset_name, data in [("all events", df), ("without tied SMD", df[~df["smd_tied"]])]:
        for scenario, sub in data.groupby("scenario"):
            for v in variants:
                means = sub.groupby("type")[v].mean()
                medians = sub.groupby("type")[v].median()
                rank_rows.append({"events": subset_name, "scenario": scenario, "variant": v,
                                  "ranking_mean": ranking(means), "ranking_median": ranking(medians),
                                  **{f"mean_{t}": round(m, 3) for t, m in means.items()}})
    ranks = pd.DataFrame(rank_rows)
    print(ranks.to_string(index=False), "\n")
    ecsi.to_csv(f"{OUT_DIR}/sevcomp_ecsi_variants{TAG}{SUFFIX}.csv")
    ranks.to_csv(f"{OUT_DIR}/sevcomp_ecsi_rankings{TAG}{SUFFIX}.csv", index=False)

    # 4. Like-for-like: compare types within the same drought makeup
    lfl = (df.groupby(["scenario", "makeup", "type"])[["ECSI_original", "ECSI_present", "P_F"]]
             .agg(["mean", "median", "count"]))
    print("=== 4. Like-for-like comparison within drought-makeup groups ===\n", lfl.round(3), "\n")
    lfl.to_csv(f"{OUT_DIR}/sevcomp_like_for_like{TAG}{SUFFIX}.csv")

    # 5. Diagnostic: soil-moisture droughts made (mostly) of days where soil moisture equals the monthly 15th
    #    percentile exactly (deficit = 0). This happens when soil moisture is pinned at one value (e.g. saturation)
    #    for >15% of the days of a month, so that the 15th percentile equals that value.
    tied = df.assign(lat_band=pd.cut(df["lat"], [-90, -23.5, 23.5, 50, 90],
                                     labels=["S extratropics", "tropics", "N mid-lat", "N high-lat"]))
    tie_share = (tied.groupby(["scenario", "type"])["smd_tied"].mean().mul(100).round(1)
                     .rename(f"% events SMD_zero_frac>{TIE_THRESHOLD}").to_frame())
    tie_share["% events any zero-deficit SMD day"] = (tied.groupby(["scenario", "type"])["SMD_zero_frac"]
                                                     .apply(lambda x: (x > 0).mean() * 100).round(1))
    by_band = (tied.groupby(["scenario", "type", "lat_band"], observed=True)["smd_tied"]
                   .agg(["mean", "size"]).rename(columns={"mean": "share_tied", "size": "n_events"}))
    print("=== 5. Events whose soil-moisture drought is mostly zero-deficit days (tied with threshold) ===\n",
          tie_share, "\n\n", by_band.round(3), "\n")
    tie_share.to_csv(f"{OUT_DIR}/sevcomp_smd_ties{TAG}{SUFFIX}.csv")
    by_band.to_csv(f"{OUT_DIR}/sevcomp_smd_ties_by_latband{TAG}{SUFFIX}.csv")


if __name__ == "__main__":
    main()
