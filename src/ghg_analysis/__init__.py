"""AI 赋能碳中和温室气体源汇分析框架。

分层约定：
- ``orchestration`` 中的 Agent 只负责调度与解释；
- 各计算模块为确定性工具，输入输出均可追溯；
- 所有工具返回带 schema 的 JSON envelope 与工件路径。
"""

__version__ = "0.1.0"
