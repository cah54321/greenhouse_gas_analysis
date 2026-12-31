"""Orchestrator 与工具调用协议层（MCP / LangChain tool calling）。

职责：
- 定义各 Agent 可调用的确定性工具 schema 与参数校验；
- 串联 QC → 特征 → 建模 → 解释 → 不确定性 → 可视化 → 报告流水线；
- 组装统一 JSON envelope，向 LLM 暴露摘要与工件路径。
"""

from .multi_site import detect_target_columns, run_multi_site_experiment
from .pipeline import run_pipeline, run_pipeline_tool

__all__ = [
    "run_pipeline",
    "run_pipeline_tool",
    "run_multi_site_experiment",
    "detect_target_columns",
]
