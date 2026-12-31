"""DataAgent 工具接口：返回统一 JSON envelope，供 LLM 编排层调用。

工具列表：
- ``fluxnet.discover_catalog``：调用 Shuttle 生成可用数据集目录快照；
- ``fluxnet.query_catalog``：按条件筛选目录（只返回精简记录）；
- ``fluxnet.download_sites``：按站点从快照下载并解压数据；
- ``fluxnet.collect_sites``：发现（若无快照）+ 下载的一站式流程。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Union

from ghg_analysis.utils.envelope import error_envelope, success_envelope

from .catalog import (
    catalog_records,
    discover_catalog,
    filter_catalog,
    load_catalog,
    summarize_catalog,
)
from .downloader import (
    DEFAULT_ROOT_DIR,
    ShuttleLayout,
    collect_fluxnet_data,
    download_fluxnet_sites,
    ingest_local_archives,
)
from .errors import DataCollectionError


def discover_catalog_tool(
    root_dir: Union[str, Path] = DEFAULT_ROOT_DIR,
    output_dir: Optional[Union[str, Path]] = None,
    data_hubs: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """工具：生成最新的 FLUXNET Shuttle 数据目录快照。"""
    tool = "fluxnet.discover_catalog"
    try:
        layout = ShuttleLayout.from_root(root_dir).ensure()
        target_dir = Path(output_dir) if output_dir is not None else layout.catalog_dir
        snapshot_path = discover_catalog(target_dir, data_hubs=data_hubs)
        catalog = load_catalog(snapshot_path)
        summary = summarize_catalog(catalog)
        text = (
            f"已生成数据目录快照，共 {summary['total_datasets']} 条数据集"
            f"（{summary['sites']} 个站点），来源：{summary['by_data_hub']}。"
        )
        return success_envelope(
            tool=tool,
            summary=text,
            artifacts={"snapshot_file": snapshot_path.resolve().as_posix()},
            data=summary,
            provenance={"data_hubs": list(data_hubs) if data_hubs else "all"},
        )
    except Exception as exc:  # noqa: BLE001 - 工具边界统一转 envelope
        return error_envelope(tool, str(exc), type(exc).__name__)


def query_catalog_tool(
    snapshot_file: Union[str, Path],
    site_ids: Optional[Iterable[str]] = None,
    data_hubs: Optional[Sequence[str]] = None,
    igbp: Optional[Iterable[str]] = None,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    name_contains: Optional[str] = None,
    limit: int = 20,
) -> Dict[str, Any]:
    """工具：查询目录快照，返回匹配数量与前 limit 条精简记录。"""
    tool = "fluxnet.query_catalog"
    try:
        catalog = load_catalog(snapshot_file)
        filtered = filter_catalog(
            catalog,
            site_ids=site_ids,
            data_hubs=data_hubs,
            igbp=igbp,
            start_year=start_year,
            end_year=end_year,
            name_contains=name_contains,
        )
        summary = summarize_catalog(filtered)
        records = catalog_records(filtered, limit=limit)
        text = (
            f"共匹配 {summary['total_datasets']} 条数据集（{summary['sites']} 个站点），"
            f"返回前 {len(records)} 条。"
        )
        return success_envelope(
            tool=tool,
            summary=text,
            artifacts={"snapshot_file": Path(snapshot_file).resolve().as_posix()},
            data={"summary": summary, "records": records},
            provenance={
                "filters": {
                    "site_ids": list(site_ids) if site_ids else None,
                    "data_hubs": list(data_hubs) if data_hubs else None,
                    "igbp": list(igbp) if igbp else None,
                    "start_year": start_year,
                    "end_year": end_year,
                    "name_contains": name_contains,
                },
                "limit": limit,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return error_envelope(tool, str(exc), type(exc).__name__)


def _download_envelope_data(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "root_dir": result["root_dir"],
        "snapshot_file": result["snapshot_file"],
        "requested_sites": result["requested_sites"],
        "downloaded_count": len(result["downloaded"]),
        "missing_sites": result["missing_sites"],
        "errors": result["errors"],
        "downloads": result["downloaded"],
    }


def download_sites_tool(
    snapshot_file: Union[str, Path],
    site_ids: Sequence[str],
    root_dir: Union[str, Path] = DEFAULT_ROOT_DIR,
    user_info: Optional[Dict[str, Any]] = None,
    extract: bool = True,
    overwrite: bool = True,
) -> Dict[str, Any]:
    """工具：按站点从已有快照下载数据并解压，生成站点清单。"""
    tool = "fluxnet.download_sites"
    try:
        result = download_fluxnet_sites(
            snapshot_file=snapshot_file,
            site_ids=site_ids,
            root_dir=root_dir,
            user_info=user_info,
            extract=extract,
            overwrite=overwrite,
        )
        data = _download_envelope_data(result)
        manifest_paths = [d["manifest_path"] for d in result["downloaded"]]
        text = (
            f"请求 {len(result['requested_sites'])} 个站点，成功 {len(result['downloaded'])} 个"
            f"{'，缺失：' + ', '.join(result['missing_sites']) if result['missing_sites'] else ''}。"
        )
        return success_envelope(
            tool=tool,
            summary=text,
            artifacts={
                "snapshot_file": result["snapshot_file"],
                "manifests": manifest_paths,
                "extracted_dirs": [
                    d["extracted_dir"] for d in result["downloaded"] if d.get("extracted_dir")
                ],
            },
            data=data,
            provenance={
                "root_dir": result["root_dir"],
                "extract": extract,
                "overwrite": overwrite,
                "user_info_provided": user_info is not None,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return error_envelope(tool, str(exc), type(exc).__name__)


def ingest_archives_tool(
    archive_paths: Sequence[Union[str, Path]],
    snapshot_file: Union[str, Path],
    root_dir: Union[str, Path] = DEFAULT_ROOT_DIR,
    extract: bool = True,
    overwrite: bool = True,
) -> Dict[str, Any]:
    """工具：导入手动下载的 Shuttle 压缩包并校验/解压/生成清单。"""
    tool = "fluxnet.ingest_archives"
    try:
        result = ingest_local_archives(
            archive_paths=archive_paths,
            snapshot_file=snapshot_file,
            root_dir=root_dir,
            extract=extract,
            overwrite=overwrite,
        )
        data = _download_envelope_data(result)
        manifest_paths = [d["manifest_path"] for d in result["downloaded"]]
        text = (
            f"本地压缩包导入完成：成功 {len(result['downloaded'])} 个"
            f"{'，失败：' + str(result['errors']) if result['errors'] else ''}。"
        )
        return success_envelope(
            tool=tool,
            summary=text,
            artifacts={
                "snapshot_file": result["snapshot_file"],
                "manifests": manifest_paths,
                "extracted_dirs": [
                    d["extracted_dir"] for d in result["downloaded"] if d.get("extracted_dir")
                ],
            },
            data=data,
            provenance={
                "root_dir": result["root_dir"],
                "extract": extract,
                "overwrite": overwrite,
                "archive_count": len(archive_paths),
            },
        )
    except Exception as exc:  # noqa: BLE001
        return error_envelope(tool, str(exc), type(exc).__name__)


def collect_sites_tool(
    site_ids: Sequence[str],
    data_hubs: Optional[Sequence[str]] = None,
    root_dir: Union[str, Path] = DEFAULT_ROOT_DIR,
    snapshot_file: Optional[Union[str, Path]] = None,
    user_info: Optional[Dict[str, Any]] = None,
    extract: bool = True,
    overwrite: bool = True,
) -> Dict[str, Any]:
    """工具：一站式发现目录（若未提供快照）并下载指定站点数据。"""
    tool = "fluxnet.collect_sites"
    try:
        if not site_ids:
            raise DataCollectionError("site_ids 不能为空。")
        result = collect_fluxnet_data(
            site_ids=site_ids,
            data_hubs=data_hubs,
            root_dir=root_dir,
            snapshot_file=snapshot_file,
            user_info=user_info,
            extract=extract,
            overwrite=overwrite,
        )
        data = _download_envelope_data(result)
        data["catalog_summary"] = result.get("catalog_summary", {})
        manifest_paths = [d["manifest_path"] for d in result["downloaded"]]
        text = (
            f"收集完成：请求 {len(result['requested_sites'])} 个站点，"
            f"成功 {len(result['downloaded'])} 个。"
        )
        return success_envelope(
            tool=tool,
            summary=text,
            artifacts={
                "snapshot_file": result["snapshot_file"],
                "manifests": manifest_paths,
                "extracted_dirs": [
                    d["extracted_dir"] for d in result["downloaded"] if d.get("extracted_dir")
                ],
            },
            data=data,
            provenance={
                "root_dir": result["root_dir"],
                "data_hubs": list(data_hubs) if data_hubs else None,
                "extract": extract,
                "overwrite": overwrite,
                "user_info_provided": user_info is not None,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return error_envelope(tool, str(exc), type(exc).__name__)
