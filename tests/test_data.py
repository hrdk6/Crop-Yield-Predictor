"""Unit tests for data ingestion, hygiene, unit separation, and schema validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crop_yield.config import load_config
from crop_yield.data import (
    KEY_COLUMNS,
    clean_dataset,
    compute_crop_outlier_bounds,
    load_raw_dataset,
)


def test_clean_dataset_real_csv_integrity() -> None:
    cfg = load_config()
    raw = load_raw_dataset(cfg.paths.raw_csv)
    cleaned, report = clean_dataset(raw, cfg)

    assert len(raw) == 345407
    assert report["duplicate_composite_keys"] == 0
    assert int(cleaned.duplicated(subset=list(KEY_COLUMNS)).sum()) == 0
    # Ensure unlabeled rows (missing Production -> imputed Yield=0) were dropped cleanly.
    assert int(cleaned["Production"].isna().sum()) == 0
    assert int(cleaned["Crop"].isna().sum()) == 0
    assert int(cleaned["Area"].isna().sum()) == 0
    assert (cleaned["Area"] > 0).all()
    assert (cleaned["Yield"] >= 0).all()
    assert report["missing_production_with_imputed_zero_yield"] == 4960
    # Ensure exact identity Yield == Production / Area holds.
    assert report["yield_eq_production_div_area_mismatches_gt_1e3"] == 0
    # Unit separation sanity.
    assert set(cleaned["Production Units"].unique()) == {"Tonnes", "Bales", "Nuts"}
    assert set(cleaned.loc[cleaned["Production Units"] == "Nuts", "Crop"].unique()) == {"Coconut"}
    assert set(cleaned.loc[cleaned["Production Units"] == "Bales", "Crop"].unique()) == {
        "Cotton(lint)",
        "Jute",
        "Mesta",
    }
    # Ensure 2019-20 has 33 valid reporting states/UTs (DNH, DD, Manipur only have NaN placeholders)
    # and 2020-21 is partial (Uttarakhand only).
    assert report["test_2019_20_states"] == 33
    assert report["split_counts"]["test_holdout_2019_20"] == 19000
    assert report["partial_2020_21_states"] == ["Uttarakhand"]


def test_outlier_bounds_strictly_flag_extreme_typos() -> None:
    rows = []
    for i in range(100):
        rows.append({"Crop": "Rice", "Production Units": "Tonnes", "Yield": 2.0 + 0.02 * i})
    rows.append({"Crop": "Rice", "Production Units": "Tonnes", "Yield": 223.7})
    df = pd.DataFrame(rows)
    bounds = compute_crop_outlier_bounds(df.iloc[:100])
    rice_cap = float(bounds.loc[bounds["Crop"] == "Rice", "upper_bound"].iloc[0])
    assert 10.0 < rice_cap < 50.0
    assert 223.7 > rice_cap
    assert np.isfinite(rice_cap)
