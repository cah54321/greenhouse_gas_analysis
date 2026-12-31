"""QCAgent 后端：QC 语义过滤与数据预处理。

职责：
- 解析 FLUXNET 质量控制标志（QC），按语义阈值过滤并置为 NaN；
- 统一时间解析与缺失值哨兵处理；
- 输出清洗后数据（parquet）与结构化 QC 报告，并通过 envelope 暴露给 Agent。

对应文档：docs/CLAUDE.md → QCAgent
"""

from .qc import (
    DEFAULT_TARGET_COLUMNS,
    QCConfig,
    apply_qc,
    detect_qc_scheme,
    load_fluxnet_csv,
    parse_fluxnet_timestamps,
    preprocess_fluxnet_file,
    preprocess_fluxnet_tool,
)

__all__ = [
    "DEFAULT_TARGET_COLUMNS",
    "QCConfig",
    "parse_fluxnet_timestamps",
    "load_fluxnet_csv",
    "detect_qc_scheme",
    "apply_qc",
    "preprocess_fluxnet_file",
    "preprocess_fluxnet_tool",
]
