"""Compare CFD event counts and ECSI, and their change from historical to SSP3-7.0, between the original
soil-moisture drought definition and the strict one (strict_smd_reidentification.py).

Reads Data/{scenario}_severity_components{,_strictSMD}.nc and writes Data/strict_smd_comparison.csv.
ECSI is the original index (severity.py); `ECSI_present` (drought = RMS of the present components) is also given.
Changes are given both for event-pooled means (as in the severity notebook's summary table) and as the mean
over grid cells of the per-cell change (as in the ECSI change maps), over cells with events in both periods.
"""

import os

import numpy as np
import pandas as pd

from severity_components_summary import EVENT_TYPES, add_derived, load_events

FUTURE = os.environ.get("SEVCOMP_FUTURE", "ssp370")
VARIANTS = {"original": "", "strict SMD": "_strictSMD"}
SUFFIX = "_subset" if os.environ.get("SEVCOMP_SUBSET") else ""


def main():
    rows = []
    for variant, tag in VARIANTS.items():
        if not all(os.path.exists(f"Data/{s}_severity_components{tag}{SUFFIX}.nc") for s in ["historical", FUTURE]):
            print(f"Skipping {variant}: component files missing")
            continue
        hist = add_derived(load_events("historical", tag))
        fut = add_derived(load_events(FUTURE, tag))
        for t in EVENT_TYPES:
            h, f = hist[hist["type"] == t], fut[fut["type"] == t]
            row = {"variant": variant, "type": t, "n_hist": len(h), f"n_{FUTURE}": len(f),
                   "n_change_%": 100 * (len(f) / len(h) - 1) if len(h) else np.nan}
            for v in ["ECSI_original", "ECSI_present"]:
                row[f"{v}_hist"] = h[v].mean()
                row[f"{v}_{FUTURE}"] = f[v].mean()
                row[f"{v}_change_pooled"] = f[v].mean() - h[v].mean()
                hc = h.groupby(["lat", "lon"])[v].mean()
                fc = f.groupby(["lat", "lon"])[v].mean()
                row[f"{v}_change_cellmean"] = (fc - hc).dropna().mean()
            rows.append(row)
    res = pd.DataFrame(rows).set_index(["variant", "type"])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(res.round(3).T)
    for variant in res.index.get_level_values(0).unique():
        for col in ["ECSI_original_change_pooled", "ECSI_original_change_cellmean"]:
            order = res.loc[variant, col].sort_values(ascending=False)
            print(f"{variant:11s} {col:32s} " + " > ".join(f"{t} ({v:+.3f})" for t, v in order.items()))
    res.to_csv(f"Data/strict_smd_comparison{SUFFIX}.csv")


if __name__ == "__main__":
    main()
