"""ExplainAgent 后端：SHAP 可解释性与生态学合理性检查。

职责：
- 使用 SHAP TreeExplainer 计算特征贡献（全局重要性与方向）；
- 基于特征值与 SHAP 值的 Spearman 相关判断响应方向，并与生态学先验比对；
- 输出重要性 CSV、抽样 SHAP 值 parquet 与结构化摘要。

对应文档：docs/CLAUDE.md → ExplainAgent
"""

from .shap_analysis import (
    DIRECTION_RHO_THRESHOLD,
    ECOLOGICAL_EXPECTATIONS,
    explain_models_file,
    explain_models_tool,
)

__all__ = [
    "ECOLOGICAL_EXPECTATIONS",
    "DIRECTION_RHO_THRESHOLD",
    "explain_models_file",
    "explain_models_tool",
]
