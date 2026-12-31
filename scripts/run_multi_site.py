#!/usr/bin/env python
"""命令行入口：批量运行多个站点并生成多站点汇总报告。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ghg_analysis.orchestration.multi_site import run_multi_site_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description="多站点温室气体源汇实验")
    parser.add_argument(
        "csv_paths",
        nargs="+",
        help="待分析的站点 FLUXMET_HH CSV 路径",
    )
    parser.add_argument("--outputs-root", default="outputs/experiment")
    parser.add_argument("--shap-max-samples", type=int, default=1000)
    parser.add_argument("--confidence", type=float, default=0.9)
    parser.add_argument("--models", nargs="+", default=["random_forest", "xgboost"])
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()

    env = run_multi_site_experiment(
        site_csvs=[Path(p) for p in args.csv_paths],
        outputs_root=args.outputs_root,
        model_config={"models": args.models, "cv_folds": args.cv_folds},
        shap_max_samples=args.shap_max_samples,
        confidence=args.confidence,
    )
    print(json.dumps(env, ensure_ascii=False, indent=2))
    return 0 if env.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
