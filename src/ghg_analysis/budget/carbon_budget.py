"""源汇估算：将 NEE 通量积分到日尺度并判定碳源/碳汇。

约定：
- FLUXNET NEE 单位为 µmol CO2 m-2 s-1，负值表示生态系统净吸收（碳汇），正值表示净排放（碳源）；
- 第 i 个采样周期贡献的碳量为 ``NEE * 12.011e-6 g/µmol * dt_seconds``（gC m-2）；
- 按日汇总，日有效采样覆盖度低于阈值时该日标记为缺失，不参与总量积分；
- 总净通量 < 0 判定为碳汇，> 0 判定为碳源；覆盖度不足时结果需谨慎解读。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ghg_analysis.utils.envelope import error_envelope, success_envelope

CARBON_MOLAR_MASS_G = 12.011


@dataclass
class BudgetConfig:
    """源汇估算配置。"""

    target_column: str = "NEE_VUT_REF"
    time_col: str = "TIMESTAMP_START"
    min_daily_coverage: float = 0.75
    carbon_molar_mass_g: float = CARBON_MOLAR_MASS_G
    source_label: str = "碳源"
    sink_label: str = "碳汇"


def estimate_sampling_seconds(timestamps: pd.Series) -> float:
    """由时间戳中位间隔估计采样步长（秒）。"""
    ts = pd.to_datetime(timestamps, errors="coerce").dropna().sort_values()
    if len(ts) < 2:
        return 1800.0
    diffs = ts.diff().dropna().dt.total_seconds()
    diffs = diffs[diffs > 0]
    if diffs.empty:
        return 1800.0
    return float(diffs.median())


def compute_carbon_budget(
    df: pd.DataFrame,
    config: Optional[BudgetConfig] = None,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """计算日尺度源汇积分与汇总判定。"""
    cfg = config or BudgetConfig()
    if cfg.time_col not in df.columns:
        raise ValueError(f"缺少时间列 {cfg.time_col}")
    if cfg.target_column not in df.columns:
        raise ValueError(f"缺少目标列 {cfg.target_column}")

    work = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(df[cfg.time_col], errors="coerce"),
            "nee": pd.to_numeric(df[cfg.target_column], errors="coerce"),
        }
    ).dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    dt_seconds = estimate_sampling_seconds(work["timestamp"])
    expected_per_day = max(1, int(round(86400.0 / dt_seconds)))
    work["date"] = work["timestamp"].dt.date
    work["carbon_g_m2"] = work["nee"] * cfg.carbon_molar_mass_g * 1e-6 * dt_seconds

    grouped = work.groupby("date", sort=True)
    daily = grouped.agg(
        nee_mean=("nee", "mean"),
        n_valid=("nee", "count"),
        carbon_g_m2=("carbon_g_m2", lambda s: float(s.sum(min_count=1)) if s.notna().any() else np.nan),
    ).reset_index()
    daily["coverage"] = daily["n_valid"] / float(expected_per_day)
    daily["valid_day"] = daily["coverage"] >= float(cfg.min_daily_coverage)
    daily["carbon_g_m2_valid"] = daily["carbon_g_m2"].where(daily["valid_day"])

    valid_days = daily[daily["valid_day"] & daily["carbon_g_m2_valid"].notna()]
    total = float(valid_days["carbon_g_m2_valid"].sum()) if len(valid_days) else None
    if total is None:
        classification = "无法判定"
    elif total < 0:
        classification = cfg.sink_label
    elif total > 0:
        classification = cfg.source_label
    else:
        classification = "中性"

    n_days_total = int(len(daily))
    n_days_valid = int(len(valid_days))
    coverage_of_days = float(n_days_valid / n_days_total) if n_days_total else 0.0
    monthly = (
        valid_days.assign(month=pd.to_datetime(valid_days["date"]).dt.strftime("%Y-%m"))
        .groupby("month")
        .agg(
            carbon_g_m2=("carbon_g_m2_valid", "sum"),
            valid_days=("valid_day", "sum"),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    report: Dict[str, Any] = {
        "config": asdict(cfg),
        "unit": {
            "input": "umol CO2 m-2 s-1",
            "output_daily": "gC m-2 d-1",
            "output_total": "gC m-2",
        },
        "sampling_seconds": dt_seconds,
        "expected_periods_per_day": expected_per_day,
        "time_range": [
            work["timestamp"].min().isoformat() if len(work) else None,
            work["timestamp"].max().isoformat() if len(work) else None,
        ],
        "n_periods": int(len(work)),
        "n_days_total": n_days_total,
        "n_days_valid": n_days_valid,
        "valid_day_fraction": round(coverage_of_days, 4),
        "total_net_gC_m2": total,
        "mean_daily_gC_m2_d": float(valid_days["carbon_g_m2_valid"].mean()) if n_days_valid else None,
        "max_daily_uptake_gC_m2_d": float(valid_days["carbon_g_m2_valid"].min()) if n_days_valid else None,
        "max_daily_emission_gC_m2_d": float(valid_days["carbon_g_m2_valid"].max()) if n_days_valid else None,
        "source_days": int((valid_days["carbon_g_m2_valid"] > 0).sum()),
        "sink_days": int((valid_days["carbon_g_m2_valid"] < 0).sum()),
        "classification": classification,
        "monthly": monthly,
        "notes": [
            "负 NEE 为碳吸收、正 NEE 为碳排放；总净通量<0 判定为碳汇。",
            "仅对日覆盖率达标的日子积分；未达标/缺测时段未做插补，覆盖度不足时总量不代表完整年。",
        ],
        "warnings": [],
    }
    if coverage_of_days < 0.9:
        report["warnings"].append(
            f"有效积分日占比仅 {coverage_of_days:.1%}，总量不能直接作为全年/多年源汇结论。"
        )
    return daily, report


def estimate_carbon_budget_file(
    cleaned_path: Union[str, Path],
    output_dir: Union[str, Path],
    config: Optional[BudgetConfig] = None,
) -> Dict[str, Any]:
    """读取清洗后数据，计算并写出日尺度源汇 CSV 与汇总 JSON。"""
    df = pd.read_parquet(cleaned_path)
    daily, report = compute_carbon_budget(df, config)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    daily_path = out_dir / "carbon_budget_daily.csv"
    report_path = out_dir / "carbon_budget.json"
    daily.to_csv(daily_path, index=False)
    report["artifacts"] = {
        "daily_csv": daily_path.as_posix(),
        "budget_report": report_path.as_posix(),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "daily_path": daily_path,
        "report_path": report_path,
        "report": report,
    }


def estimate_carbon_budget_tool(
    cleaned_path: Union[str, Path],
    output_dir: Union[str, Path],
    config: Optional[Union[BudgetConfig, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """源汇估算工具：返回统一 JSON envelope。"""
    tool = "budget.estimate"
    try:
        if isinstance(config, dict):
            config = BudgetConfig(**config)
        result = estimate_carbon_budget_file(cleaned_path, output_dir, config)
        report = result["report"]
        total = report["total_net_gC_m2"]
        total_txt = "N/A" if total is None else f"{total:.1f} gC m-2"
        summary = (
            f"源汇估算完成：{report['n_days_valid']}/{report['n_days_total']} 个有效日，"
            f"净通量 {total_txt}，判定为「{report['classification']}」。"
        )
        return success_envelope(
            tool=tool,
            summary=summary,
            artifacts={
                "daily_csv": result["daily_path"].as_posix(),
                "budget_report": result["report_path"].as_posix(),
            },
            data={
                "classification": report["classification"],
                "total_net_gC_m2": total,
                "n_days_valid": report["n_days_valid"],
                "n_days_total": report["n_days_total"],
                "valid_day_fraction": report["valid_day_fraction"],
                "warnings": report["warnings"],
            },
            provenance={
                "cleaned_path": str(Path(cleaned_path).resolve()),
                "config": report["config"],
            },
        )
    except Exception as exc:  # noqa: BLE001
        return error_envelope(tool, str(exc), type(exc).__name__)
