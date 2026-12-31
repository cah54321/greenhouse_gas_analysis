"""ExplainAgent 后端：SHAP 特征贡献与生态学合理性检查。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd

from ghg_analysis.utils.envelope import error_envelope, success_envelope

# 生态学先验方向：+1 表示该特征增大应使预测值增大，-1 表示相反。
ECOLOGICAL_EXPECTATIONS: Dict[str, Dict[str, int]] = {
    "GPP": {"SW_IN_F": +1, "TA_F": +1, "VPD_F": -1},
    "NEE": {"SW_IN_F": -1, "TA_F": -1},  # NEE 负值为碳吸收：辐射/温度升高通常更负
    "ER": {"TA_F": +1, "SW_IN_F": +1},
}
DIRECTION_RHO_THRESHOLD = 0.1


def _select_entries(
    model_doc: Dict[str, Any],
    targets: Optional[Sequence[str]],
    model_name: Optional[str],
) -> List[Dict[str, Any]]:
    entries = list(model_doc.get("models", []))
    if targets:
        wanted = set(targets)
        entries = [e for e in entries if e["target"] in wanted]
    if model_name:
        entries = [e for e in entries if e["model"].lower() == model_name.lower()]
    if model_name:
        return entries
    # 未指定模型时，每个目标选 OOF RMSE 最小的模型
    chosen: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        key = entry["target"]
        rmse = float(entry.get("metrics", {}).get("rmse", np.inf))
        if key not in chosen or rmse < float(chosen[key].get("metrics", {}).get("rmse", np.inf)):
            chosen[key] = entry
    return list(chosen.values())


def _ecological_checks(
    target: str,
    importance: pd.DataFrame,
) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    expected = ECOLOGICAL_EXPECTATIONS.get(target, {})
    rho_map = dict(zip(importance["feature"], importance["spearman_rho"]))
    for feature, expected_sign in expected.items():
        if feature not in rho_map or pd.isna(rho_map[feature]):
            checks.append(
                {
                    "feature": feature,
                    "expected_sign": expected_sign,
                    "observed_rho": None,
                    "status": "inconclusive",
                    "message": "特征未参与模型或无法计算响应方向",
                }
            )
            continue
        rho = float(rho_map[feature])
        if abs(rho) < DIRECTION_RHO_THRESHOLD:
            status, message = "inconclusive", "效应方向不显著（|rho| < 0.1）"
        elif np.sign(rho) == expected_sign:
            status, message = "pass", "贡献方向与生态学先验一致"
        else:
            status, message = "warning", "贡献方向与生态学先验不一致，需人工复核"
        checks.append(
            {
                "feature": feature,
                "expected_sign": expected_sign,
                "observed_rho": rho,
                "status": status,
                "message": message,
            }
        )
    return checks


def _compute_shap_values(model: Any, X: np.ndarray) -> np.ndarray:
    """计算 SHAP 值。

    - XGBoost 3.x 的模型 JSON 中 ``base_score`` 为数组格式，shap 0.49 的
      TreeExplainer 解析会失败；这里改用 XGBoost 原生 ``pred_contribs=True``
      （精确 TreeSHAP，最后一列为偏置项），数值等价且更稳定；
    - 其他树模型使用 ``shap.TreeExplainer``。
    """
    if model.__class__.__module__.startswith("xgboost"):
        import xgboost as xgb

        dmatrix = xgb.DMatrix(X)
        contribs = np.asarray(model.get_booster().predict(dmatrix, pred_contribs=True), dtype=float)
        return contribs[:, :-1]
    import shap

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[0]
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    return values


def explain_models_file(
    features_path: Union[str, Path],
    model_artifacts_path: Union[str, Path],
    output_dir: Union[str, Path],
    targets: Optional[Sequence[str]] = None,
    model_name: Optional[str] = None,
    max_samples: int = 1000,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """对已训练模型计算 SHAP 全局重要性与生态学合理性检查。"""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(features_path)
    model_doc = json.loads(Path(model_artifacts_path).read_text(encoding="utf-8"))
    entries = _select_entries(model_doc, targets, model_name)
    if not entries:
        raise ValueError("未找到匹配的模型工件")

    summary: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "max_samples": int(max_samples),
        "random_seed": int(random_seed),
        "targets": {},
    }
    importance_artifacts: Dict[str, str] = {}

    for entry in entries:
        target = entry["target"]
        name = entry["model"]
        features = entry["features"]
        time_col = model_doc.get("time_col")
        # 目标值有效的行即可参与；特征缺失用训练时记录的中位数插补
        target_col = entry.get("target_column")
        if target_col and target_col in df.columns:
            sub = df.dropna(subset=[target_col]).reset_index(drop=True)
        else:
            sub = df.reset_index(drop=True)
        if sub.empty:
            continue
        if len(sub) > max_samples:
            sub = sub.sample(n=max_samples, random_state=random_seed).sort_index().reset_index(drop=True)
        X = sub[features].to_numpy(dtype=float)
        medians = entry.get("feature_medians")
        if medians is None:
            med = np.nanmedian(X, axis=0)
            medians = np.where(np.isnan(med), 0.0, med)
        medians = np.asarray(medians, dtype=float)
        X = np.where(np.isnan(X), medians[None, :], X)
        model = joblib.load(entry["path"])

        values = _compute_shap_values(model, X)

        mean_abs = np.mean(np.abs(values), axis=0)
        mean_signed = np.mean(values, axis=0)
        shap_df = pd.DataFrame(values, columns=features)
        x_df = pd.DataFrame(X, columns=features)
        rhos = []
        for feature in features:
            if x_df[feature].nunique() < 2 or shap_df[feature].nunique() < 2:
                rhos.append(np.nan)
            else:
                rhos.append(float(x_df[feature].corr(shap_df[feature], method="spearman")))

        importance = pd.DataFrame(
            {
                "feature": features,
                "mean_abs_shap": mean_abs,
                "mean_shap": mean_signed,
                "spearman_rho": rhos,
            }
        )
        importance["direction"] = np.where(
            importance["spearman_rho"].fillna(0) >= 0, "positive", "negative"
        )
        importance = importance.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

        stem = f"shap_{target}__{name}"
        importance_path = out_dir / f"{stem}_importance.csv"
        values_path = out_dir / f"{stem}_values.parquet"
        importance.to_csv(importance_path, index=False)

        values_out = shap_df.copy()
        if time_col and time_col in sub.columns:
            values_out.insert(0, time_col, sub[time_col].to_numpy())
        values_out.to_parquet(values_path, index=False)

        checks = _ecological_checks(target, importance)
        summary["targets"][target] = {
            "model": name,
            "target_column": entry.get("target_column"),
            "n_samples": int(len(sub)),
            "top_features": importance.head(10).to_dict(orient="records"),
            "importance_csv": importance_path.as_posix(),
            "shap_values_parquet": values_path.as_posix(),
            "ecological_checks": checks,
        }
        importance_artifacts[target] = importance_path.as_posix()

    summary_path = out_dir / "shap_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "summary_path": summary_path,
        "importance_artifacts": importance_artifacts,
        "summary": summary,
    }


def explain_models_tool(
    features_path: Union[str, Path],
    model_artifacts_path: Union[str, Path],
    output_dir: Union[str, Path],
    targets: Optional[Sequence[str]] = None,
    model_name: Optional[str] = None,
    max_samples: int = 1000,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """ExplainAgent 工具：返回统一 JSON envelope。"""
    tool = "explain.shap"
    try:
        result = explain_models_file(
            features_path,
            model_artifacts_path,
            output_dir,
            targets=targets,
            model_name=model_name,
            max_samples=max_samples,
            random_seed=random_seed,
        )
        summary = result["summary"]
        n_warnings = 0
        n_targets = len(summary["targets"])
        for info in summary["targets"].values():
            n_warnings += sum(1 for c in info["ecological_checks"] if c["status"] == "warning")
        text = (
            f"SHAP 解释完成：覆盖 {n_targets} 个目标，"
            f"生态学合理性检查有 {n_warnings} 项警告。"
        )
        return success_envelope(
            tool=tool,
            summary=text,
            artifacts={
                "shap_summary": result["summary_path"].as_posix(),
                "importance_csv": result["importance_artifacts"],
            },
            data={
                "targets": list(summary["targets"].keys()),
                "ecological_warnings": n_warnings,
                "top_features": {
                    t: [f["feature"] for f in info["top_features"][:5]]
                    for t, info in summary["targets"].items()
                },
            },
            provenance={
                "features_path": str(Path(features_path).resolve()),
                "model_artifacts": str(Path(model_artifacts_path).resolve()),
                "max_samples": int(max_samples),
                "random_seed": int(random_seed),
            },
        )
    except Exception as exc:  # noqa: BLE001
        return error_envelope(tool, str(exc), type(exc).__name__)
