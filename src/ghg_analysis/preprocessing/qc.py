"""QCAgent 后端：FLUXNET 通量数据的 QC 语义过滤与预处理。

主要约定（FLUXNET / ONEFlux）：
- 缺失值哨兵通常为 ``-9999``；
- ``*_QC`` 标志为 0（差）到 1（好），低于阈值视为不可靠并置为 NaN；
- 默认目标列：NEE -> NEE_VUT_REF，GPP -> GPP_NT_VUT_REF，ER -> RECO_NT_VUT_REF；
- NEE 保留 FLUXNET 符号约定（负值表示生态系统吸收 / 碳汇）。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ghg_analysis.utils.envelope import error_envelope, success_envelope

DEFAULT_TARGET_COLUMNS: Dict[str, str] = {
    "NEE": "NEE_VUT_REF",
    "GPP": "GPP_NT_VUT_REF",
    "ER": "RECO_NT_VUT_REF",
}

TARGET_FALLBACKS: Dict[str, List[str]] = {
    "NEE": ["NEE_VUT_REF", "NEE_VUT_USTAR50"],
    "GPP": ["GPP_NT_VUT_REF", "GPP_DT_VUT_REF"],
    "ER": ["RECO_NT_VUT_REF", "RECO_DT_VUT_REF"],
}


@dataclass
class QCConfig:
    """QC 配置。

    FLUXNET / ONEFlux 存在两种常见的 QC 编码：
    - ``flag``：整数等级，``0=实测；1=高质量插补；2=中等；3=差``，保留 ``<= max_qc_flag``；
    - ``fraction``：0–1 质量分数，越大越好，保留 ``>= qc_threshold``。
    ``qc_scheme="auto"`` 会在数据中自动识别：若 QC 值为 0–3 的整数则按 flag 处理，
    否则按 fraction 处理。
    """

    qc_threshold: float = 0.8
    qc_scheme: str = "auto"  # auto | flag | fraction
    max_qc_flag: int = 1     # flag 模式下保留的最大等级（0=实测，1=高质量插补）
    sentinel: float = -9999.0
    time_col: str = "TIMESTAMP_START"
    drop_night: bool = False
    interpolate_limit: int = 0  # 对特征变量做短期线性插值的最大连续周期数（0=不插值）
    target_columns: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_TARGET_COLUMNS))
    # 物理范围质控：{列名: [下界, 上界]}，超出范围的观测置为 NaN
    value_ranges: Dict[str, List[float]] = field(default_factory=dict)
    # 夜间异常质控：{列名: 夜间允许的最小值}，夜间小于该值视为非物理观测（如夜间 NEE 显著为负）
    night_lower_bounds: Dict[str, float] = field(default_factory=dict)
    night_col: str = "NIGHT"


def detect_qc_scheme(data: Union[pd.Series, pd.DataFrame]) -> str:
    """根据 QC 取值自动判断编码方式（flag 或 fraction）。

    支持传入单个 Series（逐列判断）或 DataFrame（汇总其所有 ``*_QC`` 列）。
    取值为 0–3 的整数视为 FLUXNET flag（0=实测，1=高质量插补，2=中等，3=差）；
    否则视为 0–1 质量分数（越大越好）。
    """
    if isinstance(data, pd.DataFrame):
        qc_cols = [c for c in data.columns if c.endswith("_QC")]
        if not qc_cols:
            return "fraction"
        vals = pd.concat([pd.to_numeric(data[c], errors="coerce") for c in qc_cols]).dropna()
    else:
        vals = pd.to_numeric(data, errors="coerce").dropna()
    if vals.empty:
        return "fraction"
    arr = vals.to_numpy(dtype=float)
    if np.all(np.isclose(arr, np.round(arr))) and arr.min() >= 0 and arr.max() <= 3:
        return "flag"
    return "fraction"


def parse_fluxnet_timestamps(series: pd.Series) -> pd.Series:
    """解析 FLUXNET 时间戳（优先 YYYYMMDDHHMM，兼容常见日期字符串）。"""
    raw = series.astype(str).str.strip()
    parsed = pd.to_datetime(raw, format="%Y%m%d%H%M", errors="coerce")
    missing = parsed.isna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(raw[missing], errors="coerce")
    return parsed


def load_fluxnet_csv(
    path: Union[str, Path],
    sentinel: float = -9999.0,
    time_col: str = "TIMESTAMP_START",
) -> pd.DataFrame:
    """读取 FLUXNET CSV：解析时间、替换缺失哨兵、去重并按时间排序。"""
    df = pd.read_csv(path)
    if time_col not in df.columns:
        raise ValueError(f"缺少时间列 {time_col}，现有列：{list(df.columns)[:10]}...")
    df[time_col] = parse_fluxnet_timestamps(df[time_col])
    df = df.dropna(subset=[time_col]).sort_values(time_col).reset_index(drop=True)

    for col in df.columns:
        if col == time_col:
            continue
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() == 0 and df[col].notna().sum() > 0:
            continue  # 非数值列
        converted = converted.mask(converted <= sentinel + 1.0 if sentinel < 0 else converted == sentinel)
        # 仅精确匹配哨兵及常见的 -9999 / -9999.0
        converted = converted.mask(np.isclose(converted, sentinel))
        df[col] = converted

    df = df.drop_duplicates(subset=[time_col], keep="first").reset_index(drop=True)
    return df


def _resolve_target_columns(df: pd.DataFrame, target_columns: Dict[str, str]) -> Dict[str, str]:
    resolved: Dict[str, str] = {}
    for target, preferred in target_columns.items():
        if preferred in df.columns:
            resolved[target] = preferred
            continue
        for candidate in TARGET_FALLBACKS.get(target, []):
            if candidate in df.columns:
                resolved[target] = candidate
                break
    return resolved


def apply_qc(
    df: pd.DataFrame,
    config: Optional[QCConfig] = None,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """执行 QC 语义过滤，返回 (清洗后数据, QC 报告)。"""
    cfg = config or QCConfig()
    cleaned = df.copy()
    ts = pd.to_datetime(df[cfg.time_col], errors="coerce") if len(df) else pd.Series(dtype="datetime64[ns]")
    report: Dict[str, Any] = {
        "config": asdict(cfg),
        "input_rows": int(len(df)),
        "time_range": [
            ts.min().isoformat() if ts.notna().any() else None,
            ts.max().isoformat() if ts.notna().any() else None,
        ],
    }

    resolved_targets = _resolve_target_columns(cleaned, cfg.target_columns)
    report["resolved_targets"] = resolved_targets
    report["variables"] = {}

    # 1) 按 *_QC 语义过滤所有带 QC 标志的变量（auto 模式下逐列识别编码方式）
    if cfg.qc_scheme not in ("auto", "flag", "fraction"):
        raise ValueError(f"不支持的 qc_scheme：{cfg.qc_scheme}（可选 auto/flag/fraction）")
    schemes_used: Dict[str, str] = {}

    for col in list(cleaned.columns):
        if col == cfg.time_col:
            continue
        qc_col = f"{col}_QC"
        if qc_col not in cleaned.columns:
            continue
        valid_before = int(cleaned[col].notna().sum())
        qc_values = pd.to_numeric(cleaned[qc_col], errors="coerce")
        col_scheme = (
            detect_qc_scheme(qc_values) if cfg.qc_scheme == "auto" else cfg.qc_scheme
        )
        if col_scheme == "flag":
            # 0=实测，1=高质量插补，2=中等，3=差；只保留 <= max_qc_flag
            keep_mask = qc_values.isna() | (qc_values <= cfg.max_qc_flag)
            rule = f"keep qc <= {cfg.max_qc_flag}"
        else:
            # 0-1 质量分数，越大越好
            keep_mask = qc_values.isna() | (qc_values >= cfg.qc_threshold)
            rule = f"keep qc >= {cfg.qc_threshold}"
        # 若 QC 缺失但数据存在，保守保留；严格场景可改为剔除
        cleaned.loc[~keep_mask, col] = np.nan
        valid_after = int(cleaned[col].notna().sum())
        schemes_used[col] = col_scheme
        report["variables"][col] = {
            "qc_column": qc_col,
            "scheme": col_scheme,
            "rule": rule,
            "valid_before": valid_before,
            "valid_after": valid_after,
            "masked_by_qc": valid_before - valid_after,
        }

    unique_schemes = set(schemes_used.values())
    report["qc_scheme_used"] = (
        "mixed" if len(unique_schemes) > 1 else (next(iter(unique_schemes)) if unique_schemes else cfg.qc_scheme)
    )
    report["qc_rule"] = (
        f"flag: keep qc <= {cfg.max_qc_flag}; fraction: keep qc >= {cfg.qc_threshold}"
    )

    # 1b) 物理范围与夜间异常过滤
    physical_qc: Dict[str, Any] = {"value_ranges": {}, "night_lower_bounds": {}}
    for col, bounds in (cfg.value_ranges or {}).items():
        if col not in cleaned.columns or len(bounds) != 2:
            continue
        low, high = float(bounds[0]), float(bounds[1])
        mask = cleaned[col].notna() & ((cleaned[col] < low) | (cleaned[col] > high))
        count = int(mask.sum())
        cleaned.loc[mask, col] = np.nan
        physical_qc["value_ranges"][col] = {
            "bounds": [low, high],
            "masked": count,
        }
    for col, lower in (cfg.night_lower_bounds or {}).items():
        if col not in cleaned.columns:
            continue
        if cfg.night_col not in cleaned.columns:
            physical_qc["night_lower_bounds"][col] = {
                "lower": float(lower),
                "masked": 0,
                "warning": f"缺少夜间标志列 {cfg.night_col}，未执行",
            }
            continue
        is_night = pd.to_numeric(cleaned[cfg.night_col], errors="coerce") == 1
        mask = is_night & cleaned[col].notna() & (cleaned[col] < float(lower))
        count = int(mask.sum())
        cleaned.loc[mask, col] = np.nan
        physical_qc["night_lower_bounds"][col] = {
            "lower": float(lower),
            "night_rows": int(is_night.sum()),
            "masked": count,
        }
    report["physical_qc"] = physical_qc

    # 2) 夜间过滤（可选：通常仅对 GPP 等光合相关量使用）
    if cfg.drop_night:
        if "SW_IN_F" in cleaned.columns:
            is_night = cleaned["SW_IN_F"].fillna(0) <= 0
            night_count = int(is_night.sum())
            for target_col in resolved_targets.values():
                if target_col in cleaned.columns:
                    cleaned.loc[is_night, target_col] = np.nan
            report["night_filtered_rows"] = night_count
        else:
            report["night_filtered_rows"] = 0
            report["warnings"] = ["drop_night=True 但缺少 SW_IN_F，未执行夜间过滤"]

    # 3) 可选：对特征变量做短期插值（不触碰目标列）
    target_cols = set(resolved_targets.values())
    if cfg.interpolate_limit and cfg.interpolate_limit > 0:
        feature_cols = [
            c for c in cleaned.columns
            if c != cfg.time_col and not c.endswith("_QC") and c not in target_cols
        ]
        cleaned[feature_cols] = (
            cleaned[feature_cols]
            .interpolate(method="linear", limit=cfg.interpolate_limit, limit_area="inside")
        )
        report["interpolate_limit"] = int(cfg.interpolate_limit)

    # 4) 删除所有目标均缺失的行
    present_target_cols = [c for c in resolved_targets.values() if c in cleaned.columns]
    if present_target_cols:
        before = len(cleaned)
        cleaned = cleaned.dropna(subset=present_target_cols, how="all").reset_index(drop=True)
        report["rows_dropped_all_targets_missing"] = int(before - len(cleaned))
    else:
        report["warnings"] = report.get("warnings", []) + ["未找到任何目标列"]

    report["output_rows"] = int(len(cleaned))
    report["columns"] = list(cleaned.columns)

    target_stats: Dict[str, Any] = {}
    for target, col in resolved_targets.items():
        if col not in cleaned.columns:
            continue
        series = cleaned[col].dropna()
        target_stats[target] = {
            "column": col,
            "non_null": int(series.size),
            "missing_ratio": round(float(1 - series.size / max(len(cleaned), 1)), 4),
            "mean": float(series.mean()) if series.size else None,
            "median": float(series.median()) if series.size else None,
            "std": float(series.std()) if series.size else None,
            "unit": "umol m-2 s-1",
        }
    report["target_stats"] = target_stats
    return cleaned, report


def preprocess_fluxnet_file(
    input_csv: Union[str, Path],
    output_dir: Union[str, Path],
    config: Optional[QCConfig] = None,
) -> Dict[str, Any]:
    """读取原始 FLUXNET CSV，执行 QC，写出 parquet 与 QC 报告。"""
    input_path = Path(input_csv).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = config or QCConfig()

    df = load_fluxnet_csv(input_path, sentinel=cfg.sentinel, time_col=cfg.time_col)
    cleaned, report = apply_qc(df, cfg)
    cleaned_path = out_dir / "cleaned_fluxnet.parquet"
    report_path = out_dir / "qc_report.json"
    cleaned.to_parquet(cleaned_path, index=False)
    report["artifacts"] = {
        "cleaned_data": cleaned_path.as_posix(),
        "qc_report": report_path.as_posix(),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def preprocess_fluxnet_tool(
    input_csv: Union[str, Path],
    output_dir: Union[str, Path],
    config: Optional[Union[QCConfig, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """QCAgent 工具：返回统一 JSON envelope。"""
    tool = "qc.preprocess"
    try:
        if isinstance(config, dict):
            config = QCConfig(**config)
        report = preprocess_fluxnet_file(input_csv, output_dir, config=config)
        summary = (
            f"QC 完成：输入 {report['input_rows']} 行，输出 {report['output_rows']} 行，"
            f"目标列 {list(report['resolved_targets'].keys())}。"
        )
        return success_envelope(
            tool=tool,
            summary=summary,
            artifacts=report["artifacts"],
            data={
                "input_rows": report["input_rows"],
                "output_rows": report["output_rows"],
                "resolved_targets": report["resolved_targets"],
                "target_stats": report["target_stats"],
            },
            provenance={"config": report["config"], "input_csv": str(Path(input_csv).resolve())},
        )
    except Exception as exc:  # noqa: BLE001
        return error_envelope(tool, str(exc), type(exc).__name__)
