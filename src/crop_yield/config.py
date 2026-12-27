"""Typed configuration loading for the Crop Yield Predictor project."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class PathsConfig:
    raw_csv: Path
    artifacts_dir: Path
    data_dir: Path
    models_dir: Path
    metrics_dir: Path
    figures_dir: Path

    def ensure_dirs(self) -> None:
        for d in (
            self.artifacts_dir,
            self.data_dir,
            self.models_dir,
            self.metrics_dir,
            self.figures_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class SplitsConfig:
    test_year: int = 2019
    partial_forward_year: int = 2020
    min_train_target_year: int = 1998
    cv_val_years: tuple[int, ...] = (2014, 2015, 2016, 2017, 2018)
    tuning_val_years: tuple[int, ...] = (2016, 2017, 2018)


@dataclass(frozen=True)
class DataConfig:
    drop_missing_production: bool = True
    drop_missing_crop_or_area: bool = True
    aggregate_crops: tuple[str, ...] = (
        "Oilseeds total",
        "Other Cereals",
        "Other Kharif pulses",
        "Other Rabi pulses",
        "Other Summer Pulses",
        "other oilseeds",
    )
    outlier_p99_multiplier: float = 5.0
    outlier_min_abs_tonnes: float = 50.0


@dataclass(frozen=True)
class FeaturesConfig:
    eb_m_crop: float = 5.0
    eb_m_crop_season: float = 5.0
    eb_m_state_crop: float = 6.0
    eb_m_state_crop_season: float = 6.0
    eb_m_district_crop: float = 5.0
    eb_m_district_crop_season: float = 4.0
    ewma_alphas: tuple[float, ...] = (0.3, 0.5)
    rolling_windows: tuple[int, ...] = (3, 5)
    use_area_features: bool = True
    use_regional_shock_features: bool = True


@dataclass(frozen=True)
class ModelingConfig:
    random_seed: int = 42
    n_jobs: int = 6
    optuna_trials_lgb: int = 18
    optuna_trials_xgb: int = 14
    optuna_trials_cat: int = 10
    conformal_alphas: tuple[float, ...] = (0.20, 0.10)
    shap_sample_size: int = 8000


@dataclass(frozen=True)
class ProjectConfig:
    paths: PathsConfig
    splits: SplitsConfig = field(default_factory=SplitsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    modeling: ModelingConfig = field(default_factory=ModelingConfig)


def _resolve(root: Path, p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (root / path)


def load_config(config_path: Path | str | None = None, root: Path | None = None) -> ProjectConfig:
    """Load YAML configuration into typed immutable dataclasses."""
    base_root = root or PROJECT_ROOT
    cfg_path = _resolve(base_root, config_path or DEFAULT_CONFIG_PATH)
    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    paths_raw = raw["paths"]
    paths = PathsConfig(
        raw_csv=_resolve(base_root, paths_raw["raw_csv"]),
        artifacts_dir=_resolve(base_root, paths_raw["artifacts_dir"]),
        data_dir=_resolve(base_root, paths_raw["data_dir"]),
        models_dir=_resolve(base_root, paths_raw["models_dir"]),
        metrics_dir=_resolve(base_root, paths_raw["metrics_dir"]),
        figures_dir=_resolve(base_root, paths_raw["figures_dir"]),
    )

    splits_raw = raw.get("splits", {})
    splits = SplitsConfig(
        test_year=int(splits_raw.get("test_year", 2019)),
        partial_forward_year=int(splits_raw.get("partial_forward_year", 2020)),
        min_train_target_year=int(splits_raw.get("min_train_target_year", 1998)),
        cv_val_years=tuple(int(y) for y in splits_raw.get("cv_val_years", [2014, 2015, 2016, 2017, 2018])),
        tuning_val_years=tuple(int(y) for y in splits_raw.get("tuning_val_years", [2016, 2017, 2018])),
    )

    data_raw = raw.get("data", {})
    data = DataConfig(
        drop_missing_production=bool(data_raw.get("drop_missing_production", True)),
        drop_missing_crop_or_area=bool(data_raw.get("drop_missing_crop_or_area", True)),
        aggregate_crops=tuple(data_raw.get("aggregate_crops", DataConfig.aggregate_crops)),
        outlier_p99_multiplier=float(data_raw.get("outlier_p99_multiplier", 5.0)),
        outlier_min_abs_tonnes=float(data_raw.get("outlier_min_abs_tonnes", 50.0)),
    )

    feat_raw = raw.get("features", {})
    features = FeaturesConfig(
        eb_m_crop=float(feat_raw.get("eb_m_crop", 5.0)),
        eb_m_crop_season=float(feat_raw.get("eb_m_crop_season", 5.0)),
        eb_m_state_crop=float(feat_raw.get("eb_m_state_crop", 6.0)),
        eb_m_state_crop_season=float(feat_raw.get("eb_m_state_crop_season", 6.0)),
        eb_m_district_crop=float(feat_raw.get("eb_m_district_crop", 5.0)),
        eb_m_district_crop_season=float(feat_raw.get("eb_m_district_crop_season", 4.0)),
        ewma_alphas=tuple(float(a) for a in feat_raw.get("ewma_alphas", [0.3, 0.5])),
        rolling_windows=tuple(int(w) for w in feat_raw.get("rolling_windows", [3, 5])),
        use_area_features=bool(feat_raw.get("use_area_features", True)),
        use_regional_shock_features=bool(feat_raw.get("use_regional_shock_features", True)),
    )

    mod_raw = raw.get("modeling", {})
    modeling = ModelingConfig(
        random_seed=int(mod_raw.get("random_seed", 42)),
        n_jobs=int(mod_raw.get("n_jobs", 6)),
        optuna_trials_lgb=int(mod_raw.get("optuna_trials_lgb", 18)),
        optuna_trials_xgb=int(mod_raw.get("optuna_trials_xgb", 14)),
        optuna_trials_cat=int(mod_raw.get("optuna_trials_cat", 10)),
        conformal_alphas=tuple(float(a) for a in mod_raw.get("conformal_alphas", [0.20, 0.10])),
        shap_sample_size=int(mod_raw.get("shap_sample_size", 8000)),
    )

    return ProjectConfig(paths=paths, splits=splits, data=data, features=features, modeling=modeling)
