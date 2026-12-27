"""One-command reproducible runner for the Crop Yield Predictor ML pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from crop_yield.config import load_config  # noqa: E402
from crop_yield.data import prepare_and_save_data  # noqa: E402
from crop_yield.eda import run_eda  # noqa: E402
from crop_yield.train import run_training_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full leak-free Crop Yield Predictor ML pipeline.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config file.")
    parser.add_argument("--skip-eda", action="store_true", help="Skip EDA chart regeneration.")
    args = parser.parse_args()

    cfg = load_config(args.config, root=ROOT)
    print("[Data] Loading, validating, cleaning, and auditing raw dataset...")
    cleaned_df, data_report = prepare_and_save_data(cfg)
    print(
        f"  Raw: {data_report['raw_rows']:,} -> Cleaned: {data_report['cleaned_rows']:,} "
        f"(Dropped {data_report['dropped_rows']:,}: {data_report['dropped_structural_rows']} structural, "
        f"{data_report['dropped_missing_production_rows']} missing Production / imputed-zero)"
    )

    if not args.skip_eda:
        print("[EDA] Generating statistical summary and publication figures...")
        eda_summary = run_eda(cleaned_df, data_report, cfg)
        nr = eda_summary["naive_r2_illusion"]
        print(
            f"  Naive R^2 Illusion check: mixed-unit crop-mean R^2={nr['crop_mean_only_r2_mixed_units_raw']:.4f}, "
            f"Tonnes crop-mean R^2={nr['crop_mean_only_r2_tonnes_raw']:.4f}"
        )

    run_training_pipeline(cleaned_df, cfg)


if __name__ == "__main__":
    main()
