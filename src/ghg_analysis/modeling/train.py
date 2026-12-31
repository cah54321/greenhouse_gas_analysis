"""ModelAgent 后端：站点尺度 NEE/GPP/ER 建模与按年分块交叉验证。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

from ghg_analysis.utils.envelope import error_envelope, success_envelope

DEFAULT_TARGET_COLUMNS: Dict[str, str] = {
    "NEE": "NEE_VUT_REF",
    "GPP": "GPP_NT_VUT_REF",
    "ER": "RECO_NT_VUT_REF",
}


@dataclass
class ModelConfig:
    """建模配置。"""

    targets: List[str] = field(default_factory=lambda: ["NEE", "GPP", "ER"])
    target_columns: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_TARGET_COLUMNS))
    models: List[str] = field(default_factory=lambda: ["random_forest", "xgboost"])
    cv_folds: int = 5
    random_seed: int = 42
    time_col: str = "TIMESTAMP_START"
    rf_n_estimators: int = 200
    rf_max_depth: Optional[int] = None
    rf_min_samples_leaf: int = 2
    xgb_n_estimators: int = 300
    xgb_learning_rate: float = 0.05
    xgb_max_depth: int = 6
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8


def make_model(name: str, config: ModelConfig):
    """按名称创建回归器。"""
    key = name.lower().strip()
    if key in ("random_forest", "rf"):
        return RandomForestRegressor(
            n_estimators=config.rf_n_estimators,
            max_depth=config.rf_max_depth,
            min_samples_leaf=config.rf_min_samples_leaf,
            n_jobs=-1,
            random_state=config.random_seed,
        )
    if key in ("xgboost", "xgb"):
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=config.xgb_n_estimators,
            learning_rate=config.xgb_learning_rate,
            max_depth=config.xgb_max_depth,
            subsample=config.xgb_subsample,
            colsample_bytree=config.xgb_colsample_bytree,
            tree_method="hist",
            n_jobs=-1,
            random_state=config.random_seed,
            verbosity=0,
        )
    raise ValueError(f"不支持的模型：{name}（可选 random_forest / xgboost）")


def column_medians(X: np.ndarray) -> np.ndarray:
    """计算各特征列中位数（全缺失列以 0 代替）。"""
    med = np.nanmedian(X, axis=0)
    return np.where(np.isnan(med), 0.0, med)


def impute_with_medians(X: np.ndarray, medians: np.ndarray) -> np.ndarray:
    """用给定中位数填补 NaN。"""
    return np.where(np.isnan(X), medians[None, :], X)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """回归指标（含平均偏差 MBE = pred - true）。"""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mbe": float(np.mean(y_pred - y_true)),
        "n": int(len(y_true)),
    }


def make_folds(
    timestamps: pd.Series,
    n_splits: int,
    seed: int = 42,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], str]:
    """生成交叉验证折：优先按年份分块（GroupKFold），年份不足时回退 KFold。"""
    ts = pd.to_datetime(timestamps, errors="coerce")
    years = ts.dt.year
    groups = years.fillna(-1).astype(int).to_numpy()
    unique_years = np.unique(groups)
    n = len(groups)
    if n < 2:
        raise ValueError("样本数不足，无法进行交叉验证")

    if len(unique_years) >= 2:
        k = min(int(n_splits), len(unique_years))
        splitter = GroupKFold(n_splits=k)
        folds = [(train, test) for train, test in splitter.split(np.zeros(n), groups=groups)]
        return folds, f"GroupKFold(n_splits={k}, groups=year)"

    # 单年/无年份信息：按时间顺序切分为连续块（避免随机打乱造成时间泄漏）
    k = max(2, min(int(n_splits), n))
    blocks = (np.arange(n) * k) // n
    folds = [
        (np.where(blocks != fold)[0], np.where(blocks == fold)[0])
        for fold in range(k)
    ]
    return folds, f"chronological_block_cv(n_splits={k})"


def train_models_file(
    features_path: Union[str, Path],
    output_dir: Union[str, Path],
    config: Optional[ModelConfig] = None,
) -> Dict[str, Any]:
    """对每个目标与模型执行 CV 训练，保存模型工件、预测与指标。"""
    cfg = config or ModelConfig()
    out_dir = Path(output_dir).resolve()
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(features_path)
    time_col = cfg.time_col if cfg.time_col in df.columns else None
    all_target_cols = set(cfg.target_columns.values())
    feature_names = [
        c for c in df.columns
        if c not in all_target_cols and c not in ({time_col} if time_col else set())
    ]
    if not feature_names:
        raise ValueError("未找到可用特征列")

    metrics_all: Dict[str, Any] = {"targets": {}, "cv_folds": cfg.cv_folds}
    artifact_entries: List[Dict[str, Any]] = []
    prediction_frames: List[pd.DataFrame] = []
    generated_at = datetime.now(timezone.utc).isoformat()

    for target in cfg.targets:
        target_col = cfg.target_columns.get(target)
        if target_col is None or target_col not in df.columns:
            continue
        # 仅要求目标值存在；特征缺失在中位数插补后保留更多样本
        sub = df.dropna(subset=[target_col]).reset_index(drop=True)
        if len(sub) < 10 or sub[feature_names].notna().sum().sum() == 0:
            metrics_all["targets"][target] = {"skipped": True, "reason": "有效样本不足(<10)"}
            continue

        X = sub[feature_names].to_numpy(dtype=float)
        y = sub[target_col].to_numpy(dtype=float)
        folds, cv_strategy = make_folds(sub[time_col] if time_col else pd.Series(range(len(sub))), cfg.cv_folds, cfg.random_seed)
        metrics_all["targets"][target] = {
            "column": target_col,
            "n_samples": int(len(sub)),
            "cv_strategy": cv_strategy,
            "models": {},
        }

        for model_name in cfg.models:
            oof = np.full(len(sub), np.nan, dtype=float)
            fold_metrics: List[Dict[str, Any]] = []
            for fold_idx, (train_idx, test_idx) in enumerate(folds):
                # 折内中位数插补（仅由训练折估计，避免信息泄漏）
                fold_medians = column_medians(X[train_idx])
                X_train = impute_with_medians(X[train_idx], fold_medians)
                X_test = impute_with_medians(X[test_idx], fold_medians)
                model = make_model(model_name, cfg)
                model.fit(X_train, y[train_idx])
                pred = model.predict(X_test)
                oof[test_idx] = pred
                fm = compute_metrics(y[test_idx], pred)
                fm["fold"] = fold_idx
                fold_metrics.append(fm)

            valid = ~np.isnan(oof)
            oof_metrics = compute_metrics(y[valid], oof[valid])
            model_metrics = {
                "folds": fold_metrics,
                "fold_mean": {
                    key: float(np.mean([m[key] for m in fold_metrics]))
                    for key in ("rmse", "mae", "r2", "mbe")
                },
                "oof": oof_metrics,
            }
            metrics_all["targets"][target]["models"][model_name] = model_metrics

            # 全量数据拟合最终模型（同样使用中位数插补，并记录插补值供解释复用）
            final_medians = column_medians(X)
            final_model = make_model(model_name, cfg)
            final_model.fit(impute_with_medians(X, final_medians), y)
            model_path = models_dir / f"{target}__{model_name}.joblib"
            joblib.dump(final_model, model_path)

            artifact_entries.append(
                {
                    "target": target,
                    "target_column": target_col,
                    "model": model_name,
                    "path": model_path.as_posix(),
                    "features": feature_names,
                    "feature_medians": final_medians.tolist(),
                    "n_samples": int(len(sub)),
                    "metrics": oof_metrics,
                    "saved_at": generated_at,
                }
            )
            pred_frame = pd.DataFrame(
                {
                    "target": target,
                    "target_column": target_col,
                    "model": model_name,
                    "y_true": y,
                    "y_pred": oof,
                }
            )
            if time_col:
                pred_frame.insert(0, time_col, sub[time_col].to_numpy())
            prediction_frames.append(pred_frame)

    if not artifact_entries:
        raise ValueError("没有任何目标完成建模，请检查目标列是否存在")

    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions_path = out_dir / "predictions.parquet"
    metrics_path = out_dir / "model_metrics.json"
    artifacts_path = out_dir / "model_artifacts.json"
    predictions.to_parquet(predictions_path, index=False)
    metrics_path.write_text(json.dumps(metrics_all, ensure_ascii=False, indent=2), encoding="utf-8")

    artifact_doc = {
        "generated_at": generated_at,
        "time_col": time_col,
        "features": feature_names,
        "models": artifact_entries,
        "config": asdict(cfg),
    }
    artifacts_path.write_text(json.dumps(artifact_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "predictions_path": predictions_path,
        "metrics_path": metrics_path,
        "artifacts_path": artifacts_path,
        "models_dir": models_dir,
        "metrics": metrics_all,
        "model_entries": artifact_entries,
        "config": asdict(cfg),
    }


def _best_summary(model_entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    best: Dict[str, Any] = {}
    for entry in model_entries:
        target = entry["target"]
        if target not in best or entry["metrics"]["rmse"] < best[target]["rmse"]:
            best[target] = {
                "model": entry["model"],
                "rmse": entry["metrics"]["rmse"],
                "r2": entry["metrics"]["r2"],
                "mae": entry["metrics"]["mae"],
            }
    return best


def train_models_tool(
    features_path: Union[str, Path],
    output_dir: Union[str, Path],
    config: Optional[Union[ModelConfig, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """ModelAgent 工具：返回统一 JSON envelope。"""
    tool = "modeling.train"
    try:
        if isinstance(config, dict):
            config = ModelConfig(**config)
        result = train_models_file(features_path, output_dir, config=config)
        best = _best_summary(result["model_entries"])
        parts = [
            f"{target}: {info['model']} RMSE={info['rmse']:.3f} R2={info['r2']:.3f}"
            for target, info in best.items()
        ]
        summary = "建模完成（按年分块 CV，OOF 指标）——" + "；".join(parts)
        return success_envelope(
            tool=tool,
            summary=summary,
            artifacts={
                "predictions": result["predictions_path"].as_posix(),
                "metrics": result["metrics_path"].as_posix(),
                "model_artifacts": result["artifacts_path"].as_posix(),
                "models_dir": result["models_dir"].as_posix(),
            },
            data={
                "best_models": best,
                "n_models": len(result["model_entries"]),
            },
            provenance={
                "config": result["config"],
                "features_path": str(Path(features_path).resolve()),
            },
        )
    except Exception as exc:  # noqa: BLE001
        return error_envelope(tool, str(exc), type(exc).__name__)
