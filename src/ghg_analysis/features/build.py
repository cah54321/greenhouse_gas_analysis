"""FeatureAgent 后端：由 QC 后数据构建特征矩阵与可追溯的特征字典。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ghg_analysis.utils.envelope import error_envelope, success_envelope

# 默认纳入的气象/环境驱动特征；只使用数据中实际存在的列
DEFAULT_DRIVER_FEATURES: Dict[str, Dict[str, str]] = {
    "TA_F": {"description": "近地面气温", "unit": "degC", "source": "FLUXNET"},
    "SW_IN_F": {"description": "入射短波辐射", "unit": "W m-2", "source": "FLUXNET"},
    "VPD_F": {"description": "饱和水汽压差", "unit": "hPa", "source": "FLUXNET"},
    "RH": {"description": "相对湿度", "unit": "%", "source": "FLUXNET"},
    "P_F": {"description": "降水量", "unit": "mm", "source": "FLUXNET"},
    "WS_F": {"description": "风速", "unit": "m s-1", "source": "FLUXNET"},
    "SWC_F_MDS_1": {"description": "土壤含水量（第一层）", "unit": "%", "source": "FLUXNET"},
    "TS_F_MDS_1": {"description": "土壤温度（第一层）", "unit": "degC", "source": "FLUXNET"},
    "NETRAD": {"description": "净辐射", "unit": "W m-2", "source": "FLUXNET"},
}


@dataclass
class FeatureConfig:
    """特征工程配置。"""

    time_col: str = "TIMESTAMP_START"
    target_columns: Dict[str, str] = field(
        default_factory=lambda: {
            "NEE": "NEE_VUT_REF",
            "GPP": "GPP_NT_VUT_REF",
            "ER": "RECO_NT_VUT_REF",
        }
    )
    driver_columns: List[str] = field(default_factory=list)  # 空=自动使用默认可用列
    temporal_features: bool = True
    derive_vpd: bool = True


def _derive_vpd(ta_c: pd.Series, rh_pct: pd.Series) -> pd.Series:
    """由气温(degC)与相对湿度(%)估算 VPD(hPa)。"""
    es = 0.6108 * np.exp(17.27 * ta_c / (ta_c + 237.3))  # kPa
    vpd_kpa = es * (1.0 - rh_pct / 100.0)
    return (vpd_kpa * 10.0).clip(lower=0.0)


def build_features(
    df: pd.DataFrame,
    config: Optional[FeatureConfig] = None,
) -> tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """构建特征矩阵。

    :return: (输出 DataFrame, 特征字典, 汇总信息)
    """
    cfg = config or FeatureConfig()
    if cfg.time_col not in df.columns:
        raise ValueError(f"缺少时间列 {cfg.time_col}")
    out = pd.DataFrame({cfg.time_col: pd.to_datetime(df[cfg.time_col])})

    feature_meta: Dict[str, Dict[str, str]] = {}

    # 1) 目标列（原样保留，不做变换）
    targets_present: Dict[str, str] = {}
    for target, col in cfg.target_columns.items():
        if col in df.columns:
            out[col] = df[col].astype(float)
            targets_present[target] = col

    # 2) 驱动特征
    if cfg.driver_columns:
        driver_cols = [c for c in cfg.driver_columns if c in df.columns]
    else:
        driver_cols = [c for c in DEFAULT_DRIVER_FEATURES if c in df.columns]

    for col in driver_cols:
        out[col] = df[col].astype(float)
        meta = DEFAULT_DRIVER_FEATURES.get(col, {"description": col, "unit": "", "source": "FLUXNET"})
        feature_meta[col] = {"description": meta["description"], "unit": meta["unit"], "source": meta["source"]}

    # 2b) 可选的 VPD 派生（数据缺少 VPD_F 时）
    if cfg.derive_vpd and "VPD_F" not in out.columns and "TA_F" in df.columns and "RH" in df.columns:
        out["VPD_F"] = _derive_vpd(df["TA_F"].astype(float), df["RH"].astype(float))
        driver_cols.append("VPD_F")
        feature_meta["VPD_F"] = {
            "description": "饱和水汽压差（由 TA_F 与 RH 派生）",
            "unit": "hPa",
            "source": "derived: 0.6108*exp(17.27*T/(T+237.3))*(1-RH/100)*10",
        }

    # 3) 时间周期特征
    if cfg.temporal_features:
        ts = out[cfg.time_col]
        hour = ts.dt.hour + ts.dt.minute / 60.0
        doy = ts.dt.dayofyear.astype(float)
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
        out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        for name, desc in [
            ("hour_sin", "日内周期的正弦编码"),
            ("hour_cos", "日内周期的余弦编码"),
            ("doy_sin", "年内物候周期的正弦编码"),
            ("doy_cos", "年内物候周期的余弦编码"),
        ]:
            feature_meta[name] = {"description": desc, "unit": "dimensionless", "source": "derived: timestamp"}

    feature_names = [c for c in out.columns if c not in (set(targets_present.values()) | {cfg.time_col})]
    n_before = len(out)
    if feature_names:
        out = out.dropna(subset=feature_names, how="all").reset_index(drop=True)

    info = {
        "input_rows": int(len(df)),
        "output_rows": int(len(out)),
        "rows_dropped_all_features_missing": int(n_before - len(out)),
        "feature_names": feature_names,
        "targets_present": targets_present,
        "missing_ratio": {
            name: round(float(out[name].isna().mean()), 4) for name in feature_names
        },
    }
    return out, feature_meta, info


def build_features_file(
    cleaned_path: Union[str, Path],
    output_dir: Union[str, Path],
    config: Optional[FeatureConfig] = None,
) -> Dict[str, Any]:
    """读取清洗后 parquet，构建特征并写出 features.parquet 与 feature_dictionary.json。"""
    cleaned = pd.read_parquet(cleaned_path)
    cfg = config or FeatureConfig()
    features_df, feature_meta, info = build_features(cleaned, cfg)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    features_path = out_dir / "features.parquet"
    dict_path = out_dir / "feature_dictionary.json"
    features_df.to_parquet(features_path, index=False)
    dictionary = {
        "features": feature_meta,
        "targets": info["targets_present"],
        "time_col": cfg.time_col,
    }
    dict_path.write_text(json.dumps(dictionary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "features_path": features_path,
        "dictionary_path": dict_path,
        "info": info,
        "config": asdict(cfg),
    }


def build_features_tool(
    cleaned_path: Union[str, Path],
    output_dir: Union[str, Path],
    config: Optional[Union[FeatureConfig, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """FeatureAgent 工具：返回统一 JSON envelope。"""
    tool = "features.build"
    try:
        if isinstance(config, dict):
            config = FeatureConfig(**config)
        result = build_features_file(cleaned_path, output_dir, config=config)
        info = result["info"]
        summary = (
            f"特征矩阵构建完成：{info['output_rows']} 行，{len(info['feature_names'])} 个特征，"
            f"目标列 {list(info['targets_present'].keys())}。"
        )
        return success_envelope(
            tool=tool,
            summary=summary,
            artifacts={
                "features": result["features_path"].as_posix(),
                "feature_dictionary": result["dictionary_path"].as_posix(),
            },
            data=info,
            provenance={"config": result["config"], "cleaned_path": str(Path(cleaned_path).resolve())},
        )
    except Exception as exc:  # noqa: BLE001
        return error_envelope(tool, str(exc), type(exc).__name__)
