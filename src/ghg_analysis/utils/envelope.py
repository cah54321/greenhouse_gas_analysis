"""工具调用的统一 JSON envelope（供 LLM Agent 读取）。

约定：
- ``status`` 为 ``"ok"`` 或 ``"error"``；
- ``summary`` 是给 LLM 的简短人类可读摘要；
- ``artifacts`` 只放文件路径，不放大规模数据；
- ``data`` 放少量结构化结果；
- ``provenance`` 记录工具版本、时间与关键参数。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from ghg_analysis import __version__


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def success_envelope(
    tool: str,
    summary: str,
    artifacts: Optional[Dict[str, Any]] = None,
    data: Optional[Dict[str, Any]] = None,
    provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """构造成功 envelope。"""
    return {
        "status": "ok",
        "tool": tool,
        "summary": summary,
        "artifacts": artifacts or {},
        "data": data or {},
        "provenance": {
            "package_version": __version__,
            "timestamp": _now_iso(),
            **(provenance or {}),
        },
    }


def error_envelope(
    tool: str,
    message: str,
    error_type: str = "DataCollectionError",
    provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """构造失败 envelope。"""
    return {
        "status": "error",
        "tool": tool,
        "summary": f"执行失败：{message}",
        "error": {"type": error_type, "message": message},
        "artifacts": {},
        "data": {},
        "provenance": {
            "package_version": __version__,
            "timestamp": _now_iso(),
            **(provenance or {}),
        },
    }
