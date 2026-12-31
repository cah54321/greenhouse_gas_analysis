"""LLM 工具注册表：统一暴露各 Agent 工具的名称、说明、参数 schema 与调度入口。

所有工具返回统一 JSON envelope（status / summary / artifacts / data / provenance），
LLM 只需读取摘要与工件路径，不直接处理大规模数据。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ghg_analysis.budget import estimate_carbon_budget_tool
from ghg_analysis.data_collection import (
    collect_sites_tool,
    discover_catalog_tool,
    download_sites_tool,
    ingest_archives_tool,
    query_catalog_tool,
)
from ghg_analysis.explainability import explain_models_tool
from ghg_analysis.features import build_features_tool
from ghg_analysis.modeling import train_models_tool
from ghg_analysis.preprocessing import preprocess_fluxnet_tool
from ghg_analysis.reporting import generate_report_tool
from ghg_analysis.uncertainty import uncertainty_intervals_tool
from ghg_analysis.utils.envelope import error_envelope
from ghg_analysis.visualization import generate_figures_tool

from .multi_site import run_multi_site_experiment
from .pipeline import run_pipeline


def dispatch_tool(name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """按工具名调度确定性工具，返回 JSON envelope。"""
    args = dict(arguments or {})
    try:
        if name == "fluxnet.discover_catalog":
            return discover_catalog_tool(**args)
        if name == "fluxnet.query_catalog":
            return query_catalog_tool(**args)
        if name == "fluxnet.download_sites":
            return download_sites_tool(**args)
        if name == "fluxnet.ingest_archives":
            return ingest_archives_tool(**args)
        if name == "fluxnet.collect_sites":
            return collect_sites_tool(**args)
        if name == "qc.preprocess":
            return preprocess_fluxnet_tool(**args)
        if name == "features.build":
            return build_features_tool(**args)
        if name == "modeling.train":
            return train_models_tool(**args)
        if name == "explain.shap":
            return explain_models_tool(**args)
        if name == "uncertainty.intervals":
            return uncertainty_intervals_tool(**args)
        if name == "budget.estimate":
            return estimate_carbon_budget_tool(**args)
        if name == "visualization.figures":
            return generate_figures_tool(**args)
        if name == "report.generate":
            return generate_report_tool(**args)
        if name == "pipeline.run":
            return run_pipeline(**args)
        if name == "experiment.multi_site":
            return run_multi_site_experiment(**args)
        return error_envelope("tool.dispatch", f"未知工具：{name}", "UnknownToolError")
    except TypeError as exc:
        return error_envelope(name, f"参数错误：{exc}", "ToolArgumentError")
    except Exception as exc:  # noqa: BLE001
        return error_envelope(name, str(exc), type(exc).__name__)


TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "fluxnet.discover_catalog",
        "description": "调用 FLUXNET Shuttle listall 生成可用站点目录快照 CSV（ameriflux/icos/tern）。",
        "parameters": {
            "type": "object",
            "properties": {
                "root_dir": {"type": "string"},
                "data_hubs": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
    {
        "name": "fluxnet.query_catalog",
        "description": "按站点/数据源/IGBP/年份/名称筛选目录快照，返回匹配数与前 limit 条记录。",
        "parameters": {
            "type": "object",
            "properties": {
                "snapshot_file": {"type": "string"},
                "site_ids": {"type": "array", "items": {"type": "string"}},
                "data_hubs": {"type": "array", "items": {"type": "string"}},
                "igbp": {"type": "array", "items": {"type": "string"}},
                "start_year": {"type": "integer"},
                "end_year": {"type": "integer"},
                "name_contains": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["snapshot_file"],
        },
    },
    {
        "name": "fluxnet.ingest_archives",
        "description": "导入手动下载的 Shuttle zip 压缩包，执行校验、安全解压并生成站点清单。",
        "parameters": {
            "type": "object",
            "properties": {
                "archive_paths": {"type": "array", "items": {"type": "string"}},
                "snapshot_file": {"type": "string"},
                "root_dir": {"type": "string"},
            },
            "required": ["archive_paths", "snapshot_file"],
        },
    },
    {
        "name": "fluxnet.collect_sites",
        "description": "一站式发现目录并下载指定站点数据（需显式给出 site_ids）。",
        "parameters": {
            "type": "object",
            "properties": {
                "site_ids": {"type": "array", "items": {"type": "string"}},
                "data_hubs": {"type": "array", "items": {"type": "string"}},
                "root_dir": {"type": "string"},
                "snapshot_file": {"type": "string"},
                "user_info": {"type": "object"},
            },
            "required": ["site_ids"],
        },
    },
    {
        "name": "qc.preprocess",
        "description": "FLUXNET CSV 的 QC 语义过滤、物理范围/夜间异常过滤，输出清洗 parquet 与 QC 报告。",
        "parameters": {
            "type": "object",
            "properties": {
                "input_csv": {"type": "string"},
                "output_dir": {"type": "string"},
                "config": {"type": "object"},
            },
            "required": ["input_csv", "output_dir"],
        },
    },
    {
        "name": "features.build",
        "description": "由清洗数据构建特征矩阵与特征字典（气象驱动 + 时间周期编码）。",
        "parameters": {
            "type": "object",
            "properties": {
                "cleaned_path": {"type": "string"},
                "output_dir": {"type": "string"},
                "config": {"type": "object"},
            },
            "required": ["cleaned_path", "output_dir"],
        },
    },
    {
        "name": "modeling.train",
        "description": "训练 NEE/GPP/ER 模型（RandomForest/XGBoost），按年分块或时间块交叉验证。",
        "parameters": {
            "type": "object",
            "properties": {
                "features_path": {"type": "string"},
                "output_dir": {"type": "string"},
                "config": {"type": "object"},
            },
            "required": ["features_path", "output_dir"],
        },
    },
    {
        "name": "explain.shap",
        "description": "计算 SHAP 特征重要性与响应方向，并做生态学合理性检查。",
        "parameters": {
            "type": "object",
            "properties": {
                "features_path": {"type": "string"},
                "model_artifacts_path": {"type": "string"},
                "output_dir": {"type": "string"},
                "targets": {"type": "array", "items": {"type": "string"}},
                "model_name": {"type": "string"},
                "max_samples": {"type": "integer"},
            },
            "required": ["features_path", "model_artifacts_path", "output_dir"],
        },
    },
    {
        "name": "uncertainty.intervals",
        "description": "基于 OOF 预测生成共形预测/Bootstrap（可选分位数回归）不确定性区间与覆盖率报告。",
        "parameters": {
            "type": "object",
            "properties": {
                "predictions_path": {"type": "string"},
                "output_dir": {"type": "string"},
                "confidence": {"type": "number"},
                "methods": {"type": "array", "items": {"type": "string"}},
                "targets": {"type": "array", "items": {"type": "string"}},
                "model_name": {"type": "string"},
            },
            "required": ["predictions_path", "output_dir"],
        },
    },
    {
        "name": "budget.estimate",
        "description": "对 NEE 通量按日积分（单位 gC m-2）并判定阶段碳源/碳汇。",
        "parameters": {
            "type": "object",
            "properties": {
                "cleaned_path": {"type": "string"},
                "output_dir": {"type": "string"},
                "config": {"type": "object"},
            },
            "required": ["cleaned_path", "output_dir"],
        },
    },
    {
        "name": "visualization.figures",
        "description": "生成预测对比图、不确定性区间图与 SHAP 重要性图。",
        "parameters": {
            "type": "object",
            "properties": {
                "predictions_path": {"type": "string"},
                "intervals_path": {"type": "string"},
                "shap_summary_path": {"type": "string"},
                "output_dir": {"type": "string"},
            },
        },
    },
    {
        "name": "report.generate",
        "description": "汇总工件生成可追溯的 Markdown 源汇估算报告。",
        "parameters": {
            "type": "object",
            "properties": {
                "artifacts_dir": {"type": "string"},
                "output_dir": {"type": "string"},
                "figures_dir": {"type": "string"},
                "title": {"type": "string"},
            },
            "required": ["artifacts_dir", "output_dir"],
        },
    },
    {
        "name": "pipeline.run",
        "description": "对单个站点 CSV 运行完整流水线（QC→特征→建模→SHAP→不确定性→源汇→图表→报告）。",
        "parameters": {
            "type": "object",
            "properties": {
                "input_csv": {"type": "string"},
                "outputs_root": {"type": "string"},
                "qc_config": {"type": "object"},
                "feature_config": {"type": "object"},
                "model_config": {"type": "object"},
                "shap_max_samples": {"type": "integer"},
                "confidence": {"type": "number"},
            },
            "required": ["input_csv"],
        },
    },
    {
        "name": "experiment.multi_site",
        "description": "批量运行多个站点并汇总对比指标、覆盖率与源汇估算。",
        "parameters": {
            "type": "object",
            "properties": {
                "site_csvs": {"type": "array", "items": {"type": "string"}},
                "outputs_root": {"type": "string"},
                "model_config": {"type": "object"},
            },
            "required": ["site_csvs"],
        },
    },
]

_TOOL_BY_NAME: Dict[str, Dict[str, Any]] = {spec["name"]: spec for spec in TOOL_SPECS}


def list_tool_specs() -> List[Dict[str, Any]]:
    """返回全部工具的 JSON schema 描述。"""
    return TOOL_SPECS


def get_tool_spec(name: str) -> Dict[str, Any]:
    if name not in _TOOL_BY_NAME:
        raise KeyError(f"未知工具：{name}")
    return _TOOL_BY_NAME[name]
