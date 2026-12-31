"""可视化模块：Matplotlib / Seaborn / Plotly 静态图与 Streamlit 交互展示。

职责：
- 生成通量预测时序图、不确定性区间图与 SHAP 特征重要性图；
- 输出图表统一保存到 ``outputs/figures/``，供报告与前端引用。
"""

from .plots import (
    generate_figures_file,
    generate_figures_tool,
    plot_predictions,
    plot_shap_importance,
    plot_uncertainty,
)

__all__ = [
    "plot_predictions",
    "plot_uncertainty",
    "plot_shap_importance",
    "generate_figures_file",
    "generate_figures_tool",
]
