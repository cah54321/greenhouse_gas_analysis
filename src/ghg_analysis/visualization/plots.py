"""可视化模块：生成预测对比、不确定性区间与 SHAP 重要性图（无界面后端）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ghg_analysis.utils.envelope import error_envelope, success_envelope

plt.rcParams["axes.unicode_minus"] = False


def _time_column(df: pd.DataFrame) -> Optional[str]:
    for col in ("TIMESTAMP_START", "timestamp", "time"):
        if col in df.columns:
            return col
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    return None


def plot_predictions(
    df: pd.DataFrame,
    target: str,
    model: str,
    out_path: Path,
    max_points: int = 2000,
) -> Path:
    sub = df.dropna(subset=["y_true", "y_pred"]).copy()
    if len(sub) > max_points:
        sub = sub.iloc[:: max(1, len(sub) // max_points)]
    time_col = _time_column(sub)
    x = pd.to_datetime(sub[time_col]) if time_col else np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, sub["y_true"].to_numpy(), label="Observed", lw=0.8, alpha=0.8)
    ax.plot(x, sub["y_pred"].to_numpy(), label="Predicted (OOF)", lw=0.8, alpha=0.8)
    ax.set_title(f"{target} ({model}): observed vs predicted")
    ax.set_ylabel("Flux (umol m-2 s-1)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_uncertainty(
    df: pd.DataFrame,
    target: str,
    model: str,
    method: str,
    out_path: Path,
    max_points: int = 500,
) -> Path:
    sub = df.dropna(subset=["y_true", "y_pred", "lower", "upper"]).copy()
    if len(sub) > max_points:
        sub = sub.iloc[-max_points:]
    time_col = _time_column(sub)
    x = pd.to_datetime(sub[time_col]) if time_col else np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(x, sub["lower"], sub["upper"], alpha=0.25, label=f"{method} interval")
    ax.plot(x, sub["y_true"].to_numpy(), label="Observed", lw=0.8)
    ax.plot(x, sub["y_pred"].to_numpy(), label="Predicted", lw=0.8)
    ax.set_title(f"{target} ({model}): prediction interval ({method})")
    ax.set_ylabel("Flux (umol m-2 s-1)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_shap_importance(
    importance_csv: Union[str, Path],
    target: str,
    out_path: Path,
    top_n: int = 10,
) -> Path:
    imp = pd.read_csv(importance_csv).head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, max(3, 0.35 * len(imp))))
    ax.barh(imp["feature"], imp["mean_abs_shap"])
    ax.set_xlabel("mean(|SHAP value|)")
    ax.set_title(f"{target}: top feature contributions")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_figures_file(
    predictions_path: Optional[Union[str, Path]] = None,
    intervals_path: Optional[Union[str, Path]] = None,
    shap_summary_path: Optional[Union[str, Path]] = None,
    output_dir: Union[str, Path] = "outputs/figures",
    targets: Optional[Sequence[str]] = None,
    max_points: int = 2000,
) -> Dict[str, Any]:
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    figures: List[Dict[str, str]] = []

    if predictions_path and Path(predictions_path).exists():
        preds = pd.read_parquet(predictions_path)
        if targets:
            preds = preds[preds["target"].isin(set(targets))]
        for (target, model), group in preds.groupby(["target", "model"], sort=False):
            path = out_dir / f"predictions_{target}__{model}.png"
            plot_predictions(group, target, model, path, max_points=max_points)
            figures.append({"kind": "predictions", "target": target, "model": model, "path": path.as_posix()})

    if intervals_path and Path(intervals_path).exists():
        intervals = pd.read_parquet(intervals_path)
        if targets:
            intervals = intervals[intervals["target"].isin(set(targets))]
        for (target, model, method), group in intervals.groupby(["target", "model", "method"], sort=False):
            path = out_dir / f"uncertainty_{target}__{model}__{method}.png"
            plot_uncertainty(group, target, model, method, path)
            figures.append(
                {"kind": "uncertainty", "target": target, "model": model, "method": method, "path": path.as_posix()}
            )

    if shap_summary_path and Path(shap_summary_path).exists():
        summary = json.loads(Path(shap_summary_path).read_text(encoding="utf-8"))
        for target, info in summary.get("targets", {}).items():
            if targets and target not in set(targets):
                continue
            csv_path = info.get("importance_csv")
            if csv_path and Path(csv_path).exists():
                path = out_dir / f"shap_importance_{target}.png"
                plot_shap_importance(csv_path, target, path)
                figures.append({"kind": "shap_importance", "target": target, "path": path.as_posix()})

    return {"figures": figures, "output_dir": out_dir}


def generate_figures_tool(
    predictions_path: Optional[Union[str, Path]] = None,
    intervals_path: Optional[Union[str, Path]] = None,
    shap_summary_path: Optional[Union[str, Path]] = None,
    output_dir: Union[str, Path] = "outputs/figures",
    targets: Optional[Sequence[str]] = None,
    max_points: int = 2000,
) -> Dict[str, Any]:
    """可视化工具：返回统一 JSON envelope。"""
    tool = "visualization.figures"
    try:
        result = generate_figures_file(
            predictions_path=predictions_path,
            intervals_path=intervals_path,
            shap_summary_path=shap_summary_path,
            output_dir=output_dir,
            targets=targets,
            max_points=max_points,
        )
        paths = [f["path"] for f in result["figures"]]
        return success_envelope(
            tool=tool,
            summary=f"已生成 {len(paths)} 张图，输出目录：{result['output_dir'].as_posix()}。",
            artifacts={"figures": paths, "figures_dir": result["output_dir"].as_posix()},
            data={"count": len(paths), "figures": result["figures"]},
            provenance={"targets": list(targets) if targets else None},
        )
    except Exception as exc:  # noqa: BLE001
        return error_envelope(tool, str(exc), type(exc).__name__)
