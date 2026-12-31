"""多站点批量实验：对多个 FLUXNET 站点运行流水线并汇总对比。"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd

from ghg_analysis.utils.envelope import error_envelope, success_envelope

from .pipeline import run_pipeline

DEFAULT_TARGET_COLUMNS_DT = {
    "NEE": "NEE_VUT_REF",
    "GPP": "GPP_DT_VUT_REF",
    "ER": "RECO_DT_VUT_REF",
}
DEFAULT_TARGET_COLUMNS_NT = {
    "NEE": "NEE_VUT_REF",
    "GPP": "GPP_NT_VUT_REF",
    "ER": "RECO_NT_VUT_REF",
}
DEFAULT_VALUE_RANGES = {
    "NEE_VUT_REF": [-80.0, 80.0],
    "GPP_DT_VUT_REF": [-5.0, 100.0],
    "RECO_DT_VUT_REF": [-5.0, 60.0],
    "GPP_NT_VUT_REF": [-5.0, 100.0],
    "RECO_NT_VUT_REF": [-5.0, 60.0],
}


def detect_target_columns(csv_path: Union[str, Path]) -> Dict[str, str]:
    """根据文件列名选择目标列：优先白天分割（DT），否则回退夜间分割（NT）。"""
    cols = set(pd.read_csv(csv_path, nrows=0).columns)
    if {"NEE_VUT_REF", "GPP_DT_VUT_REF", "RECO_DT_VUT_REF"} <= cols:
        return dict(DEFAULT_TARGET_COLUMNS_DT)
    if {"NEE_VUT_REF", "GPP_NT_VUT_REF", "RECO_NT_VUT_REF"} <= cols:
        return dict(DEFAULT_TARGET_COLUMNS_NT)
    mapping: Dict[str, str] = {}
    if "NEE_VUT_REF" in cols:
        mapping["NEE"] = "NEE_VUT_REF"
    if "GPP_NT_VUT_REF" in cols:
        mapping["GPP"] = "GPP_NT_VUT_REF"
    elif "GPP_DT_VUT_REF" in cols:
        mapping["GPP"] = "GPP_DT_VUT_REF"
    if "RECO_NT_VUT_REF" in cols:
        mapping["ER"] = "RECO_NT_VUT_REF"
    elif "RECO_DT_VUT_REF" in cols:
        mapping["ER"] = "RECO_DT_VUT_REF"
    if not mapping:
        raise ValueError(f"未找到标准目标列：{csv_path}")
    return mapping


def _site_id_from_path(csv_path: Path) -> str:
    parent = csv_path.parent.name
    if parent and parent not in (".", ".."):
        return parent
    return csv_path.stem.split("_")[1] if "_" in csv_path.stem else csv_path.stem


def _site_meta(site_id: str, manifests_dir: Optional[Union[str, Path]]) -> Dict[str, Any]:
    if not manifests_dir:
        return {}
    manifest = Path(manifests_dir) / f"{site_id}.json"
    if not manifest.exists():
        return {}
    try:
        doc = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    meta = doc.get("metadata", {})
    return {
        "site_name": meta.get("site_name"),
        "data_hub": meta.get("data_hub") or doc.get("data_hub"),
        "igbp": meta.get("igbp"),
        "first_year": meta.get("first_year"),
        "last_year": meta.get("last_year"),
    }


def _collect_site_result(site_id: str, site_dir: Path) -> Dict[str, Any]:
    art = site_dir / "artifacts"
    result: Dict[str, Any] = {"site_id": site_id, "outputs_dir": site_dir.as_posix(), "targets": {}}
    metrics_path = art / "model_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        for target, tinfo in metrics.get("targets", {}).items():
            if tinfo.get("skipped"):
                continue
            models = tinfo.get("models", {})
            if not models:
                continue
            best_name = min(models, key=lambda m: models[m].get("oof", {}).get("rmse", float("inf")))
            oof = models[best_name].get("oof", {})
            result["targets"][target] = {
                "best_model": best_name,
                "oof_rmse": oof.get("rmse"),
                "oof_mae": oof.get("mae"),
                "oof_r2": oof.get("r2"),
                "oof_mbe": oof.get("mbe"),
                "n_samples": oof.get("n"),
                "cv_strategy": tinfo.get("cv_strategy"),
            }
    unc_path = art / "uncertainty_report.json"
    if unc_path.exists():
        unc = json.loads(unc_path.read_text(encoding="utf-8"))
        for target, info in result["targets"].items():
            key = f"{target}__{info['best_model']}"
            group = unc.get("groups", {}).get(key)
            if group:
                conformal = group.get("methods", {}).get("conformal", {})
                info["conformal_coverage_eval"] = conformal.get("empirical_coverage_eval")
                info["conformal_width"] = conformal.get("mean_interval_width")
    budget_path = art / "carbon_budget.json"
    if budget_path.exists():
        budget = json.loads(budget_path.read_text(encoding="utf-8"))
        result["budget"] = {
            "classification": budget.get("classification"),
            "total_net_gC_m2": budget.get("total_net_gC_m2"),
            "mean_daily_gC_m2_d": budget.get("mean_daily_gC_m2_d"),
            "valid_day_fraction": budget.get("valid_day_fraction"),
            "n_days_valid": budget.get("n_days_valid"),
            "n_days_total": budget.get("n_days_total"),
            "warnings": budget.get("warnings", []),
        }
    qc_path = art / "qc_report.json"
    if qc_path.exists():
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
        result["qc"] = {
            "input_rows": qc.get("input_rows"),
            "output_rows": qc.get("output_rows"),
            "qc_scheme_used": qc.get("qc_scheme_used"),
            "resolved_targets": qc.get("resolved_targets"),
        }
    shap_path = art / "shap_summary.json"
    if shap_path.exists():
        shap = json.loads(shap_path.read_text(encoding="utf-8"))
        result["shap_warnings"] = sum(
            1
            for tinfo in shap.get("targets", {}).values()
            for c in tinfo.get("ecological_checks", [])
            if c.get("status") == "warning"
        )
        result["shap_top_features"] = {
            t: [f["feature"] for f in info.get("top_features", [])[:3]]
            for t, info in shap.get("targets", {}).items()
        }
    return result


def run_multi_site_experiment(
    site_csvs: Sequence[Union[str, Path]],
    outputs_root: Union[str, Path] = "outputs/experiment",
    manifests_dir: Optional[Union[str, Path]] = "data/raw/fluxnet_shuttle/manifests",
    model_config: Optional[Dict[str, Any]] = None,
    shap_max_samples: int = 1000,
    confidence: float = 0.9,
) -> Dict[str, Any]:
    """对多个站点逐个运行流水线，输出对比汇总 CSV/JSON/Markdown。"""
    tool = "experiment.multi_site"
    try:
        if not site_csvs:
            raise ValueError("site_csvs 不能为空")
        root = Path(outputs_root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        base_model_cfg: Dict[str, Any] = {
            "models": ["random_forest", "xgboost"],
            "cv_folds": 5,
            "rf_n_estimators": 100,
            "xgb_n_estimators": 200,
        }
        if model_config:
            base_model_cfg.update(model_config)

        site_results: List[Dict[str, Any]] = []
        failed: List[Dict[str, str]] = []
        for csv_path in site_csvs:
            path = Path(csv_path).resolve()
            site_id = _site_id_from_path(path)
            targets = detect_target_columns(path)
            qc_config = {
                "qc_threshold": 0.8,
                "qc_scheme": "auto",
                "max_qc_flag": 1,
                "target_columns": targets,
                "value_ranges": DEFAULT_VALUE_RANGES,
                "night_lower_bounds": {"NEE_VUT_REF": -5.0},
            }
            model_cfg = dict(base_model_cfg)
            model_cfg["target_columns"] = targets
            env = run_pipeline(
                path,
                outputs_root=root / site_id,
                qc_config=qc_config,
                feature_config={"target_columns": targets},
                model_config=model_cfg,
                shap_max_samples=shap_max_samples,
                confidence=confidence,
                uncertainty_methods=("conformal", "bootstrap"),
                report_title=f"{site_id} 站点通量源汇估算报告",
            )
            if env.get("status") != "ok":
                failed.append({"site_id": site_id, "error": env.get("summary", "unknown")})
                continue
            result = _collect_site_result(site_id, root / site_id)
            result.update(_site_meta(site_id, manifests_dir))
            result["target_columns"] = targets
            site_results.append(result)

        # 汇总明细表（每站点×目标一行）
        rows: List[Dict[str, Any]] = []
        for res in site_results:
            budget = res.get("budget", {})
            for target, info in res.get("targets", {}).items():
                rows.append(
                    {
                        "site_id": res["site_id"],
                        "site_name": res.get("site_name"),
                        "igbp": res.get("igbp"),
                        "data_hub": res.get("data_hub"),
                        "target": target,
                        "best_model": info.get("best_model"),
                        "oof_rmse": info.get("oof_rmse"),
                        "oof_mae": info.get("oof_mae"),
                        "oof_r2": info.get("oof_r2"),
                        "n_samples": info.get("n_samples"),
                        "conformal_coverage_eval": info.get("conformal_coverage_eval"),
                        "conformal_width": info.get("conformal_width"),
                        "budget_classification": budget.get("classification"),
                        "budget_total_net_gC_m2": budget.get("total_net_gC_m2"),
                        "valid_day_fraction": budget.get("valid_day_fraction"),
                        "shap_warnings": res.get("shap_warnings"),
                    }
                )
        summary_df = pd.DataFrame(rows)
        csv_path = root / "multi_site_summary.csv"
        json_path = root / "multi_site_summary.json"
        md_path = root / "multi_site_report.md"
        summary_df.to_csv(csv_path, index=False)
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "site_count": len(site_results),
            "failed": failed,
            "sites": site_results,
        }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        # Markdown 汇总
        lines = [
            "# 多站点通量源汇实验汇总",
            "",
            f"- 生成时间（UTC）：{payload['generated_at']}",
            f"- 成功站点：{len(site_results)}，失败：{len(failed)}",
            "- 目标列：优先使用 DT 分割（GPP_DT_VUT_REF / RECO_DT_VUT_REF）；NEE 为 NEE_VUT_REF。",
            "",
            "## 站点指标",
            "",
        ]
        if not summary_df.empty:
            cols = [
                "site_id", "igbp", "target", "best_model", "oof_rmse", "oof_r2",
                "conformal_coverage_eval", "budget_classification", "budget_total_net_gC_m2",
                "valid_day_fraction",
            ]
            cols = [c for c in cols if c in summary_df.columns]
            header = "| " + " | ".join(cols) + " |"
            sep = "| " + " | ".join(["---"] * len(cols)) + " |"
            lines.extend([header, sep])
            for _, row in summary_df.iterrows():
                vals = []
                for c in cols:
                    v = row[c]
                    if isinstance(v, float):
                        vals.append(f"{v:.4g}")
                    else:
                        vals.append("" if pd.isna(v) else str(v))
                lines.append("| " + " | ".join(vals) + " |")
        lines.append("")
        if failed:
            lines.append("## 失败站点")
            for item in failed:
                lines.append(f"- {item['site_id']}: {item['error']}")
            lines.append("")
        md_path.write_text("\n".join(lines), encoding="utf-8")

        return success_envelope(
            tool=tool,
            summary=(
                f"多站点实验完成：成功 {len(site_results)} 个站点"
                f"{'，失败 ' + str(len(failed)) if failed else ''}；汇总报告 {md_path.as_posix()}。"
            ),
            artifacts={
                "summary_csv": csv_path.as_posix(),
                "summary_json": json_path.as_posix(),
                "summary_report": md_path.as_posix(),
                "outputs_root": root.as_posix(),
            },
            data={"site_count": len(site_results), "failed": failed, "sites": [r["site_id"] for r in site_results]},
            provenance={"model_config": base_model_cfg, "confidence": confidence},
        )
    except Exception as exc:  # noqa: BLE001
        return error_envelope(tool, str(exc), type(exc).__name__)
