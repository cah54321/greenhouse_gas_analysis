"""UncertaintyAgent 后端：共形预测、Bootstrap 与分位数回归区间。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ghg_analysis.utils.envelope import error_envelope, success_envelope


def conformal_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidence: float = 0.9,
    calibration_fraction: float = 0.7,
) -> tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """分裂式共形预测（基于 OOF 残差，按时间顺序划分校准/评估集）。"""
    n = len(y_true)
    residuals = np.abs(y_true - y_pred)
    n_cal = max(1, min(n - 1, int(round(n * calibration_fraction)))) if n > 1 else n
    cal_res = residuals[:n_cal]
    eval_res = residuals[n_cal:] if n > n_cal else residuals
    # 有限样本共形分位数：ceil((n+1)*(1-alpha))/n
    alpha = 1.0 - confidence
    level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q = float(np.quantile(cal_res, level, method="higher"))
    lower = y_pred - q
    upper = y_pred + q
    eval_coverage = float(np.mean(eval_res <= q)) if len(eval_res) else float("nan")
    info = {
        "nominal_coverage": float(confidence),
        "quantile_level": level,
        "quantile": q,
        "n_calibration": int(n_cal),
        "n_evaluation": int(len(eval_res)),
        "calibration_coverage": float(np.mean(cal_res <= q)),
        "empirical_coverage_eval": eval_coverage,
        "mean_interval_width": float(np.mean(upper - lower)),
    }
    return lower, upper, info


def bootstrap_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidence: float = 0.9,
    n_bootstrap: int = 500,
    random_seed: int = 42,
    calibration_fraction: float = 0.7,
) -> tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """残差 Bootstrap 预测区间（百分位数法）。"""
    n = len(y_true)
    residuals = y_true - y_pred
    rng = np.random.default_rng(random_seed)
    n_cal = max(1, min(n - 1, int(round(n * calibration_fraction)))) if n > 1 else n
    cal_res = residuals[:n_cal]
    samples = rng.choice(cal_res, size=(n_bootstrap, len(cal_res)), replace=True)
    alpha = 1.0 - confidence
    lo_q = np.quantile(samples, alpha / 2.0, axis=1)
    hi_q = np.quantile(samples, 1.0 - alpha / 2.0, axis=1)
    mean_lo = float(np.mean(lo_q))
    mean_hi = float(np.mean(hi_q))
    lower = y_pred + mean_lo
    upper = y_pred + mean_hi
    # 逐次 bootstrap 区间的平均覆盖率作为参考（评估段）
    eval_res = residuals[n_cal:] if n > n_cal else residuals
    eval_cov = float(np.mean((eval_res >= mean_lo) & (eval_res <= mean_hi)))
    info = {
        "nominal_coverage": float(confidence),
        "n_bootstrap": int(n_bootstrap),
        "n_calibration": int(n_cal),
        "n_evaluation": int(len(eval_res)),
        "empirical_coverage_eval": eval_cov,
        "mean_interval_width": float(np.mean(upper - lower)),
        "random_seed": int(random_seed),
    }
    return lower, upper, info


def quantile_regression_interval(
    features_path: Union[str, Path],
    target_column: str,
    feature_names: Sequence[str],
    confidence: float = 0.9,
    test_fraction: float = 0.2,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """分位数回归区间（时间序列后段留出评估，GradientBoosting quantile loss）。"""
    from sklearn.ensemble import GradientBoostingRegressor

    df = pd.read_parquet(features_path)
    sub = df.dropna(subset=[target_column] + list(feature_names)).reset_index(drop=True)
    if len(sub) < 20:
        return {"skipped": True, "reason": "有效样本不足(<20)"}
    split = int(len(sub) * (1.0 - test_fraction))
    X_train, X_test = sub.iloc[:split][list(feature_names)], sub.iloc[split:][list(feature_names)]
    y_train, y_test = sub.iloc[:split][target_column], sub.iloc[split:][target_column]
    alpha = 1.0 - confidence
    lower_model = GradientBoostingRegressor(loss="quantile", alpha=alpha / 2.0, random_state=random_seed)
    upper_model = GradientBoostingRegressor(loss="quantile", alpha=1.0 - alpha / 2.0, random_state=random_seed)
    lower_model.fit(X_train, y_train)
    upper_model.fit(X_train, y_train)
    lower = lower_model.predict(X_test)
    upper = upper_model.predict(X_test)
    # 保证区间下界 <= 上界
    lo = np.minimum(lower, upper)
    hi = np.maximum(lower, upper)
    y = y_test.to_numpy()
    coverage = float(np.mean((y >= lo) & (y <= hi)))
    return {
        "nominal_coverage": float(confidence),
        "n_train": int(split),
        "n_test": int(len(y)),
        "empirical_coverage_eval": coverage,
        "mean_interval_width": float(np.mean(hi - lo)),
        "test_fraction": float(test_fraction),
    }


def uncertainty_intervals_file(
    predictions_path: Union[str, Path],
    output_dir: Union[str, Path],
    confidence: float = 0.9,
    methods: Sequence[str] = ("conformal", "bootstrap"),
    targets: Optional[Sequence[str]] = None,
    model_name: Optional[str] = None,
    features_path: Optional[Union[str, Path]] = None,
    model_artifacts_path: Optional[Union[str, Path]] = None,
    random_seed: int = 42,
    n_bootstrap: int = 500,
    calibration_fraction: float = 0.7,
) -> Dict[str, Any]:
    """为 OOF 预测生成预测区间与覆盖率报告。"""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = pd.read_parquet(predictions_path)
    method_set = {m.lower() for m in methods}
    unknown = method_set - {"conformal", "bootstrap", "quantile"}
    if unknown:
        raise ValueError(f"不支持的不确定性方法：{sorted(unknown)}")

    if targets:
        preds = preds[preds["target"].isin(set(targets))]
    if model_name:
        preds = preds[preds["model"].str.lower() == model_name.lower()]
        if preds.empty:
            raise ValueError(f"预测文件中没有模型 {model_name} 的记录")

    time_col = "TIMESTAMP_START" if "TIMESTAMP_START" in preds.columns else (
        preds.columns[0] if pd.api.types.is_datetime64_any_dtype(preds[preds.columns[0]]) else None
    )
    interval_frames: List[pd.DataFrame] = []
    report: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "confidence": float(confidence),
        "methods": sorted(method_set),
        "groups": {},
    }

    model_doc = None
    if "quantile" in method_set:
        if not features_path or not model_artifacts_path:
            raise ValueError("quantile 方法需要同时提供 features_path 与 model_artifacts_path")
        model_doc = json.loads(Path(model_artifacts_path).read_text(encoding="utf-8"))

    for (target, model), group in preds.groupby(["target", "model"], sort=False):
        g = group.dropna(subset=["y_true", "y_pred"])
        if time_col and time_col in g.columns:
            g = g.sort_values(time_col)
        g = g.reset_index(drop=True)
        y_true = g["y_true"].to_numpy(dtype=float)
        y_pred = g["y_pred"].to_numpy(dtype=float)
        if len(y_true) < 2:
            continue
        key = f"{target}__{model}"
        group_report: Dict[str, Any] = {"n_samples": int(len(g)), "methods": {}}

        if "conformal" in method_set:
            lower, upper, info = conformal_interval(
                y_true, y_pred, confidence=confidence, calibration_fraction=calibration_fraction
            )
            group_report["methods"]["conformal"] = info
            interval_frames.append(
                pd.DataFrame(
                    {
                        **({time_col: g[time_col].to_numpy()} if time_col and time_col in g.columns else {}),
                        "target": target,
                        "model": model,
                        "method": "conformal",
                        "y_true": y_true,
                        "y_pred": y_pred,
                        "lower": lower,
                        "upper": upper,
                    }
                )
            )
        if "bootstrap" in method_set:
            lower, upper, info = bootstrap_interval(
                y_true,
                y_pred,
                confidence=confidence,
                n_bootstrap=n_bootstrap,
                random_seed=random_seed,
                calibration_fraction=calibration_fraction,
            )
            group_report["methods"]["bootstrap"] = info
            interval_frames.append(
                pd.DataFrame(
                    {
                        **({time_col: g[time_col].to_numpy()} if time_col and time_col in g.columns else {}),
                        "target": target,
                        "model": model,
                        "method": "bootstrap",
                        "y_true": y_true,
                        "y_pred": y_pred,
                        "lower": lower,
                        "upper": upper,
                    }
                )
            )
        if "quantile" in method_set and model_doc is not None:
            entry = next(
                (
                    e for e in model_doc.get("models", [])
                    if e["target"] == target and e["model"] == model
                ),
                None,
            )
            if entry is not None:
                group_report["methods"]["quantile"] = quantile_regression_interval(
                    features_path=features_path,
                    target_column=entry["target_column"],
                    feature_names=entry["features"],
                    confidence=confidence,
                    random_seed=random_seed,
                )
        report["groups"][key] = group_report

    if not interval_frames:
        raise ValueError("没有生成任何不确定性区间")

    intervals = pd.concat(interval_frames, ignore_index=True)
    intervals_path = out_dir / "uncertainty_intervals.parquet"
    report_path = out_dir / "uncertainty_report.json"
    intervals.to_parquet(intervals_path, index=False)
    report["intervals_path"] = intervals_path.as_posix()
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "intervals_path": intervals_path,
        "report_path": report_path,
        "report": report,
    }


def uncertainty_intervals_tool(
    predictions_path: Union[str, Path],
    output_dir: Union[str, Path],
    confidence: float = 0.9,
    methods: Sequence[str] = ("conformal", "bootstrap"),
    targets: Optional[Sequence[str]] = None,
    model_name: Optional[str] = None,
    features_path: Optional[Union[str, Path]] = None,
    model_artifacts_path: Optional[Union[str, Path]] = None,
    random_seed: int = 42,
    n_bootstrap: int = 500,
    calibration_fraction: float = 0.7,
) -> Dict[str, Any]:
    """UncertaintyAgent 工具：返回统一 JSON envelope。"""
    tool = "uncertainty.intervals"
    try:
        result = uncertainty_intervals_file(
            predictions_path=predictions_path,
            output_dir=output_dir,
            confidence=confidence,
            methods=methods,
            targets=targets,
            model_name=model_name,
            features_path=features_path,
            model_artifacts_path=model_artifacts_path,
            random_seed=random_seed,
            n_bootstrap=n_bootstrap,
            calibration_fraction=calibration_fraction,
        )
        report = result["report"]
        coverage: Dict[str, Any] = {}
        for group, info in report["groups"].items():
            for method, stats in info["methods"].items():
                if "empirical_coverage_eval" in stats:
                    coverage[f"{group}:{method}"] = round(stats["empirical_coverage_eval"], 4)
        summary = (
            f"不确定性区间生成完成：{len(report['groups'])} 组，"
            f"名义置信度 {confidence:.0%}，方法 {report['methods']}。"
        )
        return success_envelope(
            tool=tool,
            summary=summary,
            artifacts={
                "intervals": result["intervals_path"].as_posix(),
                "uncertainty_report": result["report_path"].as_posix(),
            },
            data={"coverage_eval": coverage, "groups": list(report["groups"].keys())},
            provenance={
                "confidence": confidence,
                "methods": list(methods),
                "n_bootstrap": int(n_bootstrap),
                "random_seed": int(random_seed),
                "predictions_path": str(Path(predictions_path).resolve()),
            },
        )
    except Exception as exc:  # noqa: BLE001
        return error_envelope(tool, str(exc), type(exc).__name__)
