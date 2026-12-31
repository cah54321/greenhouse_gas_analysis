"""ReportAgent 后端：可追溯的源汇估算报告生成。

职责：
- 汇总 QC、特征、模型指标、SHAP 摘要与不确定性报告等工件；
- 生成人类可读的 Markdown 报告并列出图表与工件路径；
- 报告中记录生成时间、工具版本与符号/单位约定（provenance）。

对应文档：docs/CLAUDE.md → ReportAgent
"""

from .report import generate_report_file, generate_report_tool

__all__ = ["generate_report_file", "generate_report_tool"]
