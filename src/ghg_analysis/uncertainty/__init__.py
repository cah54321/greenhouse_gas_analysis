"""UncertaintyAgent 后端：不确定性区间与分解。

职责：
- 共形预测（基于 OOF 残差的分裂式共形区间，含有限样本分位数）；
- 残差 Bootstrap 预测区间；
- 可选分位数回归（GradientBoosting quantile loss，后段留出评估）；
- 输出区间 parquet 与覆盖率/区间宽度报告。

对应文档：docs/CLAUDE.md → UncertaintyAgent
"""

from .intervals import (
    bootstrap_interval,
    conformal_interval,
    quantile_regression_interval,
    uncertainty_intervals_file,
    uncertainty_intervals_tool,
)

__all__ = [
    "conformal_interval",
    "bootstrap_interval",
    "quantile_regression_interval",
    "uncertainty_intervals_file",
    "uncertainty_intervals_tool",
]
