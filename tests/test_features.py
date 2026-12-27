"""Strict temporal causality and edge-case tests for CausalFeatureEngine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crop_yield.features import CausalFeatureEngine, build_causal_panel, get_feature_columns


def _make_synthetic_panel() -> pd.DataFrame:
    rows = []
    for yr in (2015, 2016, 2017, 2018, 2019):
        for dist, base in (("DIST_A", 2.0), ("DIST_B", 3.5)):
            yld = base + 0.1 * (yr - 2015)
            rows.append(
                {
                    "State": "S1",
                    "District": dist,
                    "Crop": "Rice",
                    "Season": "Kharif",
                    "Year": f"{yr}-{str(yr+1)[-2:]}",
                    "year_start": yr,
                    "Production Units": "Tonnes",
                    "Area": 1000.0 + 50.0 * (yr - 2015),
                    "Production": yld * (1000.0 + 50.0 * (yr - 2015)),
                    "Yield": yld,
                    "log1p_yield": float(np.log1p(yld)),
                    "is_zero_yield": 0,
                    "is_aggregate_crop": 0,
                }
            )
    return pd.DataFrame(rows)


def test_strict_temporal_causality_adversarial_poison() -> None:
    """Poisoning yields at year `t` and ALL years > `t` MUST leave features at years <= `t` bit-identical."""
    df_clean = _make_synthetic_panel()
    df_poison = df_clean.copy()
    mask_future = df_poison["year_start"] >= 2018
    df_poison.loc[mask_future, "Yield"] = 999999.0
    df_poison.loc[mask_future, "Production"] = 999999999.0
    df_poison.loc[mask_future, "log1p_yield"] = float(np.log1p(999999.0))

    f_clean, m_clean, _ = build_causal_panel(df_clean, min_target_year=2016, max_target_year=2019)
    f_poison, m_poison, _ = build_causal_panel(df_poison, min_target_year=2016, max_target_year=2019)

    check_rows = m_clean["year_start"] <= 2018
    assert check_rows.sum() == 6
    num_cols = [c for c in f_clean.columns if c not in ("State", "District", "Crop", "Season", "Production Units")]
    np.testing.assert_allclose(
        f_clean.loc[check_rows, num_cols].to_numpy(dtype=np.float64),
        f_poison.loc[check_rows, num_cols].to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )

    # Confirm poisoning 2018 DOES affect 2019 features (sanity check that history IS used!).
    rows_2019 = m_clean["year_start"] == 2019
    diff = np.abs(
        f_clean.loc[rows_2019, "dcs_last_log"].to_numpy()
        - f_poison.loc[rows_2019, "dcs_last_log"].to_numpy()
    )
    assert np.all(diff > 1.0)


def test_cold_start_unseen_entity_graceful_fallback() -> None:
    """Unseen state/district/crop (like Laddakh 2019-20) must yield finite priors and zero NaN crash."""
    df = _make_synthetic_panel()
    _, _, engine = build_causal_panel(df, min_target_year=2016, max_target_year=2018)

    query = pd.DataFrame(
        [
            {
                "State": "Laddakh",
                "District": "KARGIL",
                "Crop": "Rice",
                "Season": "Kharif",
                "Production Units": "Tonnes",
                "year_start": 2019,
                "Area": 250.0,
                "is_aggregate_crop": 0,
            },
            {
                "State": "BrandNewState",
                "District": "BrandNewDist",
                "Crop": "BrandNewCrop",
                "Season": "Rabi",
                "Production Units": "Tonnes",
                "year_start": 2019,
                "Area": 10.0,
                "is_aggregate_crop": 0,
            },
        ]
    )
    feats = engine.transform_batch(query)
    assert len(feats) == 2
    assert np.all(np.isfinite(feats["anchor_prior"].to_numpy()))
    assert np.all(feats["has_dcs_history"].to_numpy() == 0.0)
    assert np.all(feats["has_district_history"].to_numpy() == 0.0)
    assert np.all(feats["dcs_hist_count"].to_numpy() == 0.0)


def test_batch_vs_single_row_inference_zero_skew() -> None:
    """Single-row transform_batch must match batch transform_batch identically."""
    df = _make_synthetic_panel()
    _, _, engine = build_causal_panel(df, min_target_year=2016, max_target_year=2018)
    cols = ["State", "District", "Crop", "Season", "Production Units", "year_start", "Area", "is_aggregate_crop"]
    q_all = df.loc[df["year_start"] == 2019, cols].reset_index(drop=True)
    b_out = engine.transform_batch(q_all)
    s_out = pd.concat([engine.transform_batch(q_all.iloc[[i]]) for i in range(len(q_all))], axis=0).reset_index(drop=True)

    num_cols = [c for c in get_feature_columns("full") if c not in ("State", "District", "Crop", "Season", "Production Units")]
    np.testing.assert_allclose(
        b_out[num_cols].to_numpy(dtype=np.float64),
        s_out[num_cols].to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=1e-7,
        equal_nan=True,
    )


def test_non_monotonic_update_rejected() -> None:
    df = _make_synthetic_panel()
    engine = CausalFeatureEngine()
    engine.update(df.loc[df["year_start"] == 2017])
    try:
        engine.update(df.loc[df["year_start"] == 2016])
        raise AssertionError("Expected ValueError on non-monotonic year update")
    except ValueError:
        pass


def test_engine_pickle_roundtrip_exact() -> None:
    """Serialized CausalFeatureEngine must unpickle cleanly and yield identical predictions."""
    import pickle

    df = _make_synthetic_panel()
    _, _, engine = build_causal_panel(df, min_target_year=2016, max_target_year=2018)
    restored = pickle.loads(pickle.dumps(engine))
    cols = ["State", "District", "Crop", "Season", "Production Units", "year_start", "Area", "is_aggregate_crop"]
    q = df.loc[df["year_start"] == 2019, cols].reset_index(drop=True)
    f1 = engine.transform_batch(q)
    f2 = restored.transform_batch(q)
    num_cols = [c for c in get_feature_columns("full") if c not in ("State", "District", "Crop", "Season", "Production Units")]
    np.testing.assert_allclose(
        f1[num_cols].to_numpy(dtype=np.float64),
        f2[num_cols].to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )
