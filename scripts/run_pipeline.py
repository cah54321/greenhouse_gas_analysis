#!/usr/bin/env python
"""命令行入口：对单个 FLUXNET 站点清洗数据执行完整源汇分析流水线。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ghg_analysis.orchestration import run_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="运行碳中和温室气体源汇分析流水线")
    parser.add_argument("input_csv", help="FLUXNET 原始 CSV 路径")
    parser.add_argument("--outputs-root", default="outputs", help="输出根目录（默认 outputs）")
    parser.add_argument("--qc-threshold", type=float, default=0.8, help="QC 阈值（默认 0.8）")
    parser.add_argument("--confidence", type=float, default=0.9, help="不确定性置信度（默认 0.9）")
    parser.add_argument("--shap-max-samples", type=int, default=1000)
    parser.add_argument("--models", nargs="+", default=["random_forest", "xgboost"])
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()

    env = run_pipeline(
        args.input_csv,
        outputs_root=args.outputs_root,
        qc_config={"qc_threshold": args.qc_threshold},
        model_config={"models": args.models, "cv_folds": args.cv_folds},
        shap_max_samples=args.shap_max_samples,
        confidence=args.confidence,
    )
    print(json.dumps(env, ensure_ascii=False, indent=2))
    return 0 if env.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
