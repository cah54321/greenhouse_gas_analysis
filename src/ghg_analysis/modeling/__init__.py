"""ModelAgent 后端：站点尺度 NEE/GPP/ER 建模。

职责：
- 使用 scikit-learn / XGBoost 训练碳通量模型；
- 以年份分块交叉验证（GroupKFold）避免时间泄漏，输出 OOF 预测与指标；
- 保存模型工件（joblib）、预测值（parquet）与模型清单，供解释与不确定性模块使用。

对应文档：docs/CLAUDE.md → ModelAgent
"""

from .train import (
    DEFAULT_TARGET_COLUMNS,
    ModelConfig,
    compute_metrics,
    make_folds,
    make_model,
    train_models_file,
    train_models_tool,
)

__all__ = [
    "DEFAULT_TARGET_COLUMNS",
    "ModelConfig",
    "make_model",
    "make_folds",
    "compute_metrics",
    "train_models_file",
    "train_models_tool",
]
