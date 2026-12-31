"""FLUXNET Shuttle 数据目录（snapshot CSV）的发现、加载与筛选。

Shuttle 的 ``listall`` 会把各数据源（AmeriFlux / ICOS / TERN）的可用数据集
写成带时间戳的 CSV 快照。本模块负责调用它，并提供面向 Agent / 用户的查询接口。
"""

from __future__ import annotations

import asyncio
import inspect
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import pandas as pd

from .errors import DataCollectionError

# Shuttle 快照标准列（与 fluxnet_shuttle.shuttle.listall 保持一致）
CATALOG_COLUMNS: List[str] = [
    "data_hub",
    "site_id",
    "site_name",
    "location_lat",
    "location_long",
    "igbp",
    "network",
    "team_member_name",
    "team_member_role",
    "team_member_email",
    "first_year",
    "last_year",
    "download_link",
    "fluxnet_product_name",
    "product_citation",
    "product_id",
    "oneflux_code_version",
    "product_source_network",
]

REQUIRED_COLUMNS: List[str] = [
    "data_hub",
    "site_id",
    "site_name",
    "first_year",
    "last_year",
    "download_link",
    "fluxnet_product_name",
]

# 便于 LLM 阅读的精简列
SUMMARY_COLUMNS: List[str] = [
    "site_id",
    "site_name",
    "data_hub",
    "igbp",
    "location_lat",
    "location_long",
    "first_year",
    "last_year",
    "fluxnet_product_name",
]

SUPPORTED_DATA_HUBS = ("ameriflux", "icos", "tern")


def _resolve_awaitable(value: Any) -> Any:
    """兼容 Shuttle 的 sync/async 双模式 API。

    fluxnet_shuttle 通过装饰器让 ``listall/download`` 在普通脚本中同步返回，
    在已运行事件循环（如 Jupyter）中返回 coroutine。后者放到独立线程里执行，
    避免调用方必须改写为 async。
    """
    if not inspect.isawaitable(value):
        return value
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(value)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, value).result()


def _import_shuttle():
    try:
        import fluxnet_shuttle
    except ImportError as exc:  # pragma: no cover - 环境缺失时的友好提示
        raise DataCollectionError(
            "未安装 fluxnet-shuttle。请克隆官方仓库并安装：\n"
            "  git clone https://github.com/fluxnet/shuttle.git third_party/fluxnet-shuttle\n"
            "  pip install -e third_party/fluxnet-shuttle\n"
            f"原始错误：{exc}"
        ) from exc
    return fluxnet_shuttle


def get_shuttle_version() -> str:
    """返回已安装的 fluxnet-shuttle 版本（不可用时返回 unknown）。"""
    try:
        from importlib.metadata import version

        return version("fluxnet-shuttle")
    except Exception:  # pragma: no cover
        return "unknown"


def validate_data_hubs(data_hubs: Optional[Sequence[str]]) -> Optional[List[str]]:
    """校验并规范化数据源名称（小写）。"""
    if data_hubs is None:
        return None
    normalized = [h.strip().lower() for h in data_hubs if h and h.strip()]
    if not normalized:
        return None
    invalid = sorted(set(normalized) - set(SUPPORTED_DATA_HUBS))
    if invalid:
        raise DataCollectionError(
            f"不支持的数据源：{invalid}；可选：{list(SUPPORTED_DATA_HUBS)}"
        )
    return normalized


def discover_catalog(
    output_dir: Union[str, Path],
    data_hubs: Optional[Sequence[str]] = None,
) -> Path:
    """调用 FLUXNET Shuttle 的 ``listall`` 生成最新目录快照 CSV。

    :param output_dir: 快照保存目录（会自动创建）
    :param data_hubs: 数据源子集，如 ``["ameriflux", "icos"]``；None 表示全部
    :return: 生成的快照 CSV 路径
    """
    hubs = validate_data_hubs(data_hubs)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shuttle = _import_shuttle()
    result = shuttle.listall(data_hubs=hubs, output_dir=str(out_dir))
    snapshot_path = Path(_resolve_awaitable(result))
    if not snapshot_path.is_absolute():
        snapshot_path = (out_dir / snapshot_path).resolve()
    if not snapshot_path.exists():
        raise DataCollectionError(f"Shuttle 未生成快照文件：{snapshot_path}")
    return snapshot_path


def load_catalog(snapshot_file: Union[str, Path]) -> pd.DataFrame:
    """读取快照 CSV，校验必需列并规范化数值列。"""
    path = Path(snapshot_file)
    if not path.exists():
        raise DataCollectionError(f"快照文件不存在：{path}")
    df = pd.read_csv(path, dtype={"site_id": str, "data_hub": str})
    df = df.dropna(how="all")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataCollectionError(f"快照文件缺少必需列 {missing}：{path}")
    for col in ("first_year", "last_year"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    for col in ("location_lat", "location_long"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["site_id"] = df["site_id"].astype(str).str.strip()
    df["data_hub"] = df["data_hub"].astype(str).str.strip().str.lower()
    return df.reset_index(drop=True)


def filter_catalog(
    catalog: pd.DataFrame,
    site_ids: Optional[Iterable[str]] = None,
    data_hubs: Optional[Sequence[str]] = None,
    igbp: Optional[Iterable[str]] = None,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    name_contains: Optional[str] = None,
) -> pd.DataFrame:
    """按站点、数据源、植被类型、时间覆盖与名称筛选目录。"""
    df = catalog.copy()
    if site_ids:
        wanted = {s.strip() for s in site_ids if s and s.strip()}
        df = df[df["site_id"].isin(wanted)]
    hubs = validate_data_hubs(data_hubs)
    if hubs:
        df = df[df["data_hub"].isin(hubs)]
    if igbp:
        wanted_igbp = {g.strip().upper() for g in igbp if g and g.strip()}
        if wanted_igbp:
            df = df[df["igbp"].astype(str).str.upper().isin(wanted_igbp)]
    if start_year is not None:
        df = df[df["last_year"] >= int(start_year)]
    if end_year is not None:
        df = df[df["first_year"] <= int(end_year)]
    if name_contains:
        needle = name_contains.lower()
        mask = (
            df["site_name"].astype(str).str.lower().str.contains(needle, na=False)
            | df["site_id"].astype(str).str.lower().str.contains(needle, na=False)
        )
        df = df[mask]
    return df.reset_index(drop=True)


def summarize_catalog(catalog: pd.DataFrame) -> Dict[str, Any]:
    """生成适合放入 JSON envelope 的目录摘要。"""
    if catalog.empty:
        return {"total_datasets": 0, "sites": 0, "by_data_hub": {}}
    by_hub = catalog.groupby("data_hub").size().astype(int).to_dict()
    first = catalog["first_year"].dropna()
    last = catalog["last_year"].dropna()
    return {
        "total_datasets": int(len(catalog)),
        "sites": int(catalog["site_id"].nunique()),
        "by_data_hub": {str(k): int(v) for k, v in by_hub.items()},
        "year_range": [
            int(first.min()) if not first.empty else None,
            int(last.max()) if not last.empty else None,
        ],
    }


def catalog_records(catalog: pd.DataFrame, limit: int = 20) -> List[Dict[str, Any]]:
    """将目录行转为 JSON 可序列化的精简记录列表。"""
    cols = [c for c in SUMMARY_COLUMNS if c in catalog.columns]
    head = catalog[cols].head(max(0, int(limit)))
    records: List[Dict[str, Any]] = []
    for row in head.to_dict(orient="records"):
        clean: Dict[str, Any] = {}
        for key, value in row.items():
            if pd.isna(value):
                clean[key] = None
            elif hasattr(value, "item"):
                clean[key] = value.item()
            else:
                clean[key] = value
        records.append(clean)
    return records
