"""Orchestrator：串联 QC → 特征 → 建模 → 解释 → 不确定性 → 可视化 → 报告。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from ghg_analysis.budget import estimate_carbon_budget_tool
from ghg_analysis.explainability import explain_models_tool
from ghg_analysis.features import build_features_tool
from ghg_analysis.modeling import ModelConfig, train_models_tool
from ghg_analysis.preprocessing import QCConfig, preprocess_fluxnet_tool
from ghg_analysis.reporting import generate_report_tool
from ghg_analysis.uncertainty import uncertainty_intervals_tool
from ghg_analysis.utils.envelope import error_envelope, success_envelope
from ghg_analysis.visualization import generate_figures_tool


def run_pipeline(
    input_csv: Union[str, Path],
    outputs_root: Union[str, Path] = "outputs",
    qc_config: Optional[Union[QCConfig, Dict[str, Any]]] = None,
    feature_config: Optional[Union[Dict[str, Any], Any]] = None,
    model_config: Optional[Union[ModelConfig, Dict[str, Any]]] = None,
    shap_max_samples: int = 1000,
    confidence: float = 0.9,
    uncertainty_methods: Sequence[str] = ("conformal", "bootstrap"),
    report_title: str = "碳中和温室气体源汇估算报告",
) -> Dict[str, Any]:
    """执行完整站点尺度源汇分析流水线，返回聚合 JSON envelope。"""
    tool = "pipeline.run"
    root = Path(outputs_root).resolve()
    artifacts_dir = root / "artifacts"
    figures_dir = root / "figures"
    reports_dir = root / "reports"
    for d in (artifacts_dir, figures_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    steps: List[Dict[str, Any]] = []

    def _record(name: str, env: Dict[str, Any]) -> bool:
        steps.append({"step": name, "status": env.get("status"), "summary": env.get("summary")})
        return env.get("status") == "ok"

    # 1) QC 预处理
    env = preprocess_fluxnet_tool(input_csv, artifacts_dir, config=qc_config)
    if not _record("preprocessing", env):
        return _failed(tool, "preprocessing", env, steps, artifacts_dir, reports_dir)
    cleaned_path = env["artifacts"]["cleaned_data"]

    # 2) 特征工程
    env = build_features_tool(cleaned_path, artifacts_dir, config=feature_config)
    if not _record("features", env):
        return _failed(tool, "features", env, steps, artifacts_dir, reports_dir)
    features_path = env["artifacts"]["features"]

    # 3) 建模
    env = train_models_tool(features_path, artifacts_dir, config=model_config)
    if not _record("modeling", env):
        return _failed(tool, "modeling", env, steps, artifacts_dir, reports_dir)
    predictions_path = env["artifacts"]["predictions"]
    model_artifacts_path = env["artifacts"]["model_artifacts"]

    # 4) 可解释性
    env = explain_models_tool(
        features_path,
        model_artifacts_path,
        artifacts_dir,
        max_samples=shap_max_samples,
    )
    if not _record("explainability", env):
        return _failed(tool, "explainability", env, steps, artifacts_dir, reports_dir)
    shap_summary_path = env["artifacts"]["shap_summary"]

    # 5) 不确定性
    env = uncertainty_intervals_tool(
        predictions_path,
        artifacts_dir,
        confidence=confidence,
        methods=uncertainty_methods,
        features_path=features_path,
        model_artifacts_path=model_artifacts_path,
    )
    if not _record("uncertainty", env):
        return _failed(tool, "uncertainty", env, steps, artifacts_dir, reports_dir)
    intervals_path = env["artifacts"]["intervals"]

    # 6) 源汇估算（观测 NEE 积分）
    # 需要与 QC 解析结果一致的目标列；从 QC 报告中读取解析到的 NEE 列
    nee_column = None
    qc_report_path = artifacts_dir / "qc_report.json"
    if qc_report_path.exists():
        try:
            nee_column = json.loads(qc_report_path.read_text(encoding="utf-8")).get(
                "resolved_targets", {}
            ).get("NEE")
        except (OSError, json.JSONDecodeError):
            nee_column = None
    budget_cfg = {"target_column": nee_column} if nee_column else {}
    env = estimate_carbon_budget_tool(
        cleaned_path, artifacts_dir, config=budget_cfg or None
    )
    if not _record("budget", env):
        return _failed(tool, "budget", env, steps, artifacts_dir, reports_dir)
    budget_report_path = env["artifacts"]["budget_report"]

    # 7) 可视化
    env = generate_figures_tool(
        predictions_path=predictions_path,
        intervals_path=intervals_path,
        shap_summary_path=shap_summary_path,
        output_dir=figures_dir,
    )
    if not _record("visualization", env):
        return _failed(tool, "visualization", env, steps, artifacts_dir, reports_dir)

    # 8) 报告
    env = generate_report_tool(
        artifacts_dir,
        reports_dir,
        figures_dir=figures_dir,
        title=report_title,
    )
    if not _record("reporting", env):
        return _failed(tool, "reporting", env, steps, artifacts_dir, reports_dir)
    report_path = env["artifacts"]["report"]

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_csv": str(Path(input_csv).resolve()),
        "outputs_root": root.as_posix(),
        "steps": steps,
        "artifacts": {
            "cleaned_data": cleaned_path,
            "features": features_path,
            "predictions": predictions_path,
            "model_artifacts": model_artifacts_path,
            "shap_summary": shap_summary_path,
            "intervals": intervals_path,
            "budget_report": budget_report_path,
            "figures_dir": figures_dir.as_posix(),
            "report": report_path,
        },
    }
    manifest_path = artifacts_dir / "pipeline_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return success_envelope(
        tool=tool,
        summary=(
            f"流水线完成：{len(steps)} 个步骤全部成功；"
            f"报告 {report_path}；关键工件目录 {artifacts_dir}。"
        ),
        artifacts={
            "report": report_path,
            "pipeline_manifest": manifest_path.as_posix(),
            "artifacts_dir": artifacts_dir.as_posix(),
            "figures_dir": figures_dir.as_posix(),
            "predictions": predictions_path,
            "intervals": intervals_path,
            "shap_summary": shap_summary_path,
            "budget_report": budget_report_path,
        },
        data={"steps": steps},
        provenance={
            "input_csv": str(Path(input_csv).resolve()),
            "confidence": confidence,
            "uncertainty_methods": list(uncertainty_methods),
            "shap_max_samples": int(shap_max_samples),
        },
    )


def _failed(
    tool: str,
    failed_step: str,
    step_env: Dict[str, Any],
    steps: List[Dict[str, Any]],
    artifacts_dir: Path,
    reports_dir: Path,
) -> Dict[str, Any]:
    error = step_env.get("error", {})
    env = error_envelope(
        tool,
        f"步骤 {failed_step} 失败：{error.get('message', step_env.get('summary', 'unknown error'))}",
        error_type=error.get("type", "PipelineError"),
        provenance={"failed_step": failed_step, "steps": steps},
    )
    env["data"] = {"steps": steps, "failed_step": failed_step}
    return env


run_pipeline_tool = run_pipeline
