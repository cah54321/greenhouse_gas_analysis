"""FeatureAgent 后端：特征工程与特征字典。

职责：
- 构造气象/环境驱动特征与时间周期特征（正弦/余弦编码）；
- 缺失 VPD 时可由气温与相对湿度派生；
- 输出特征矩阵（parquet）与可追溯特征字典（JSON）。

对应文档：docs/CLAUDE.md → FeatureAgent
"""

from .build import (
    DEFAULT_DRIVER_FEATURES,
    FeatureConfig,
    build_features,
    build_features_file,
    build_features_tool,
)

__all__ = [
    "DEFAULT_DRIVER_FEATURES",
    "FeatureConfig",
    "build_features",
    "build_features_file",
    "build_features_tool",
]
