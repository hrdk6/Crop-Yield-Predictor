"""Adversarial leakage tests guaranteeing Production/Yield cannot enter any feature matrix."""

from __future__ import annotations

import pytest

from crop_yield.data import FORBIDDEN_FEATURE_COLUMNS, assert_no_leakage_columns
from crop_yield.features import get_feature_columns


@pytest.mark.parametrize(
    "mode",
    ["cold_start", "cold_start_no_area", "priors_only", "priors_and_lags", "no_area", "no_shock", "full"],
)
def test_feature_modes_contain_no_forbidden_columns(mode: str) -> None:
    cols = get_feature_columns(mode)
    assert len(cols) == len(set(cols)), f"Duplicate feature names in mode {mode}"
    assert_no_leakage_columns(cols)
    for bad in FORBIDDEN_FEATURE_COLUMNS:
        assert bad not in cols


def test_assert_no_leakage_catches_production() -> None:
    with pytest.raises(AssertionError, match="Production"):
        assert_no_leakage_columns(["State", "Crop", "Area", "Production"])
