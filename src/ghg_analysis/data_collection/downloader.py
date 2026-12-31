"""FLUXNET Shuttle 数据下载、解压与站点清单生成。"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from .archive import (
    describe_extracted_files,
    parse_archive_name,
    safe_extract_archive,
    sha256_file,
)
from .catalog import (
    _resolve_awaitable,
    discover_catalog,
    get_shuttle_version,
    load_catalog,
    summarize_catalog,
)
from .errors import DataCollectionError

DEFAULT_ROOT_DIR = Path("data/raw/fluxnet_shuttle")

_MANIFEST_METADATA_COLUMNS = [
    "site_id",
    "site_name",
    "data_hub",
    "igbp",
    "network",
    "location_lat",
    "location_long",
    "first_year",
    "last_year",
    "product_id",
    "product_citation",
    "product_source_network",
    "oneflux_code_version",
    "fluxnet_product_name",
]


@dataclass(frozen=True)
class ShuttleLayout:
    """数据收集目录布局。

    ::

        <root>/
        ├── catalog/     # listall 生成的快照 CSV
        ├── archives/    # 下载的原始 zip
        ├── sites/       # 按站点安全解压后的文件
        └── manifests/   # 每个站点的收集清单（JSON）
    """

    root: Path

    @property
    def catalog_dir(self) -> Path:
        return self.root / "catalog"

    @property
    def archives_dir(self) -> Path:
        return self.root / "archives"

    @property
    def sites_dir(self) -> Path:
        return self.root / "sites"

    @property
    def manifests_dir(self) -> Path:
        return self.root / "manifests"

    def ensure(self) -> "ShuttleLayout":
        for path in (self.root, self.catalog_dir, self.archives_dir, self.sites_dir, self.manifests_dir):
            path.mkdir(parents=True, exist_ok=True)
        return self

    @classmethod
    def from_root(cls, root_dir: Union[str, Path]) -> "ShuttleLayout":
        return cls(root=Path(root_dir).resolve())


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_metadata(row: Dict[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for key in _MANIFEST_METADATA_COLUMNS:
        if key not in row:
            continue
        value = row[key]
        if value is None:
            clean[key] = None
        elif hasattr(value, "item"):
            val = value.item()
            clean[key] = None if isinstance(val, float) and val != val else val
        elif isinstance(value, float) and value != value:
            clean[key] = None
        else:
            clean[key] = value
    return clean


def _call_shuttle_download(
    snapshot_file: Path,
    site_ids: List[str],
    archives_dir: Path,
    user_info: Optional[Dict[str, Any]] = None,
) -> List[str]:
    try:
        import fluxnet_shuttle
    except ImportError as exc:  # pragma: no cover
        raise DataCollectionError(
            "未安装 fluxnet-shuttle，请先克隆并安装官方仓库："
            "https://github.com/fluxnet/shuttle"
        ) from exc
    kwargs: Dict[str, Any] = {
        "site_ids": list(site_ids),
        "snapshot_file": str(snapshot_file),
        "output_dir": str(archives_dir),
    }
    if user_info is not None:
        kwargs["user_info"] = user_info
    result = _resolve_awaitable(fluxnet_shuttle.download(**kwargs))
    if result is None:
        return []
    return [str(p) for p in result]


def _resolve_downloaded_path(raw_path: str, archives_dir: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    candidate = archives_dir / path.name
    return candidate if candidate.exists() else path.resolve()


def _write_manifest(manifests_dir: Path, site_id: str, manifest: Dict[str, Any]) -> Path:
    path = manifests_dir / f"{site_id}.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _register_archive(
    archive_path: Path,
    site_id: str,
    row: Dict[str, Any],
    snapshot_path: Path,
    layout: ShuttleLayout,
    extract: bool,
    overwrite: bool,
    collected_at: str,
    user_info_provided: bool,
    source: str = "shuttle",
) -> Dict[str, Any]:
    """校验、解压并生成单个站点的清单与返回条目。"""
    info = parse_archive_name(archive_path.name)
    metadata = _clean_metadata(row) if row else {"site_id": site_id}

    extracted_dir: Optional[Path] = None
    extraction_summary: Dict[str, int] = {}
    if extract:
        extracted_dir = layout.sites_dir / site_id
        result = safe_extract_archive(archive_path, extracted_dir, overwrite=overwrite)
        extraction_summary = {
            "files": len(result.files),
            "extracted": len(result.extracted),
            "skipped": len(result.skipped),
        }

    digest = sha256_file(archive_path)
    manifest: Dict[str, Any] = {
        "site_id": site_id,
        "data_hub": metadata.get("data_hub"),
        "metadata": metadata,
        "archive": {
            "name": archive_path.name,
            "path": archive_path.resolve().as_posix(),
            "size_bytes": archive_path.stat().st_size,
            "sha256": digest,
            "parsed": {
                "network": info.network,
                "version": info.version,
                "run": info.run,
                "first_year": info.first_year,
                "last_year": info.last_year,
            }
            if info is not None
            else None,
        },
        "extracted": {
            "dir": extracted_dir.resolve().as_posix() if extracted_dir else None,
            "files": describe_extracted_files(extracted_dir) if extracted_dir else [],
        },
        "collected_at": collected_at,
        "provenance": {
            "tool": "ghg_analysis.data_collection",
            "source": source,
            "shuttle_version": get_shuttle_version(),
            "snapshot_file": snapshot_path.as_posix(),
            "user_info_provided": user_info_provided,
        },
    }
    manifest_path = _write_manifest(layout.manifests_dir, site_id, manifest)
    return {
        "site_id": site_id,
        "data_hub": metadata.get("data_hub"),
        "archive_path": archive_path.resolve().as_posix(),
        "manifest_path": manifest_path.resolve().as_posix(),
        "extracted_dir": extracted_dir.resolve().as_posix() if extracted_dir else None,
        "sha256": digest,
        "size_bytes": manifest["archive"]["size_bytes"],
        "extraction": extraction_summary,
    }


def download_fluxnet_sites(
    snapshot_file: Union[str, Path],
    site_ids: Sequence[str],
    root_dir: Union[str, Path] = DEFAULT_ROOT_DIR,
    user_info: Optional[Dict[str, Any]] = None,
    extract: bool = True,
    overwrite: bool = True,
) -> Dict[str, Any]:
    """按站点下载 FLUXNET Shuttle 数据并解压到站点目录。

    :param snapshot_file: ``listall`` 生成的快照 CSV
    :param site_ids: 要下载的站点列表（非空）
    :param root_dir: 数据收集根目录，默认 ``data/raw/fluxnet_shuttle``
    :param user_info: 传给 Shuttle 的用户信息（如 AmeriFlux 可选登记信息）
    :param extract: 是否解压 zip
    :param overwrite: 解压时是否覆盖已存在文件
    :return: 下载结果摘要字典（含 manifest 路径与缺失站点）
    """
    cleaned_sites = [str(s).strip() for s in site_ids if str(s).strip()]
    if not cleaned_sites:
        raise DataCollectionError("site_ids 不能为空，请显式指定要下载的站点。")

    snapshot_path = Path(snapshot_file).resolve()
    if not snapshot_path.exists():
        raise DataCollectionError(f"快照文件不存在：{snapshot_path}")

    layout = ShuttleLayout.from_root(root_dir).ensure()
    catalog = load_catalog(snapshot_path)

    known_sites = set(catalog["site_id"])
    unknown = [s for s in cleaned_sites if s not in known_sites]
    if unknown:
        raise DataCollectionError(
            f"快照中不存在的站点：{unknown}。请先查询可用站点或重新生成快照。"
        )

    # 同一站点可能对应多个数据源，按 (site_id, data_hub) 建立索引
    rows_by_product: Dict[str, Dict[str, Any]] = {}
    rows_by_site: Dict[str, List[Dict[str, Any]]] = {}
    for row in catalog[catalog["site_id"].isin(cleaned_sites)].to_dict(orient="records"):
        product_name = str(row.get("fluxnet_product_name", "") or "")
        if product_name:
            rows_by_product[product_name] = row
        rows_by_site.setdefault(str(row["site_id"]), []).append(row)

    downloaded_raw = _call_shuttle_download(
        snapshot_file=snapshot_path,
        site_ids=cleaned_sites,
        archives_dir=layout.archives_dir,
        user_info=user_info,
    )

    collected_at = _utc_now()
    downloads: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    downloaded_sites: set = set()

    for raw_path in downloaded_raw:
        archive_path = _resolve_downloaded_path(raw_path, layout.archives_dir)
        if not archive_path.exists():
            errors.append({"archive": raw_path, "error": "下载返回的文件不存在"})
            continue
        info = parse_archive_name(archive_path.name)
        row = rows_by_product.get(archive_path.name)
        if info is not None:
            site_id = info.site_id
        elif row is not None:
            site_id = str(row["site_id"])
        else:
            errors.append({"archive": archive_path.name, "error": "无法从文件名或目录映射站点"})
            continue

        if row is None:
            candidates = rows_by_site.get(site_id, [])
            row = next(
                (r for r in candidates if str(r.get("fluxnet_product_name", "")) == archive_path.name),
                candidates[0] if candidates else {},
            )
        try:
            item = _register_archive(
                archive_path=archive_path,
                site_id=site_id,
                row=row,
                snapshot_path=snapshot_path,
                layout=layout,
                extract=extract,
                overwrite=overwrite,
                collected_at=collected_at,
                user_info_provided=user_info is not None,
                source="shuttle",
            )
        except (DataCollectionError, OSError) as exc:
            errors.append({"site_id": site_id, "archive": archive_path.name, "error": str(exc)})
            continue
        downloaded_sites.add(site_id)
        downloads.append(item)

    missing_sites = [s for s in cleaned_sites if s not in downloaded_sites]
    return {
        "root_dir": layout.root.as_posix(),
        "snapshot_file": snapshot_path.as_posix(),
        "requested_sites": cleaned_sites,
        "downloaded": downloads,
        "missing_sites": missing_sites,
        "errors": errors,
        "collected_at": collected_at,
    }


def ingest_local_archives(
    archive_paths: Sequence[Union[str, Path]],
    snapshot_file: Union[str, Path],
    root_dir: Union[str, Path] = DEFAULT_ROOT_DIR,
    extract: bool = True,
    overwrite: bool = True,
) -> Dict[str, Any]:
    """导入已手动下载的 Shuttle 压缩包（如用 curl 下载），走同样的校验/解压/清单流程。

    压缩包会被复制到 ``<root>/archives/``（若不在该目录），并在 ``manifests/`` 生成清单。
    """
    paths = [Path(p).expanduser().resolve() for p in archive_paths]
    if not paths:
        raise DataCollectionError("archive_paths 不能为空。")
    snapshot_path = Path(snapshot_file).resolve()
    if not snapshot_path.exists():
        raise DataCollectionError(f"快照文件不存在：{snapshot_path}")
    layout = ShuttleLayout.from_root(root_dir).ensure()
    catalog = load_catalog(snapshot_path)
    rows_by_product: Dict[str, Dict[str, Any]] = {}
    rows_by_site: Dict[str, List[Dict[str, Any]]] = {}
    for row in catalog.to_dict(orient="records"):
        product_name = str(row.get("fluxnet_product_name", "") or "")
        if product_name:
            rows_by_product[product_name] = row
        rows_by_site.setdefault(str(row["site_id"]), []).append(row)

    collected_at = _utc_now()
    downloads: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    downloaded_sites: set = set()
    requested_sites: List[str] = []

    for src_path in paths:
        if not src_path.exists():
            errors.append({"archive": src_path.as_posix(), "error": "文件不存在"})
            continue
        archive_path = src_path
        if src_path.parent != layout.archives_dir.resolve():
            archive_path = layout.archives_dir / src_path.name
            shutil.copy2(src_path, archive_path)
        info = parse_archive_name(archive_path.name)
        row = rows_by_product.get(archive_path.name)
        if info is not None:
            site_id = info.site_id
        elif row is not None:
            site_id = str(row["site_id"])
        else:
            errors.append({"archive": archive_path.name, "error": "无法从文件名或快照映射站点"})
            continue
        if site_id not in requested_sites:
            requested_sites.append(site_id)
        if row is None:
            candidates = rows_by_site.get(site_id, [])
            row = next(
                (r for r in candidates if str(r.get("fluxnet_product_name", "")) == archive_path.name),
                candidates[0] if candidates else {},
            )
        try:
            item = _register_archive(
                archive_path=archive_path,
                site_id=site_id,
                row=row,
                snapshot_path=snapshot_path,
                layout=layout,
                extract=extract,
                overwrite=overwrite,
                collected_at=collected_at,
                user_info_provided=False,
                source="local_archive",
            )
        except (DataCollectionError, OSError) as exc:
            errors.append({"site_id": site_id, "archive": archive_path.name, "error": str(exc)})
            continue
        downloaded_sites.add(site_id)
        downloads.append(item)

    return {
        "root_dir": layout.root.as_posix(),
        "snapshot_file": snapshot_path.as_posix(),
        "requested_sites": requested_sites,
        "downloaded": downloads,
        "missing_sites": [s for s in requested_sites if s not in downloaded_sites],
        "errors": errors,
        "collected_at": collected_at,
    }


def collect_fluxnet_data(
    site_ids: Sequence[str],
    data_hubs: Optional[Sequence[str]] = None,
    root_dir: Union[str, Path] = DEFAULT_ROOT_DIR,
    snapshot_file: Optional[Union[str, Path]] = None,
    user_info: Optional[Dict[str, Any]] = None,
    extract: bool = True,
    overwrite: bool = True,
) -> Dict[str, Any]:
    """一站式收集：无快照时先 ``listall``，再按站点下载并解压。"""
    layout = ShuttleLayout.from_root(root_dir).ensure()
    if snapshot_file is None:
        snapshot_path = discover_catalog(layout.catalog_dir, data_hubs=data_hubs)
    else:
        snapshot_path = Path(snapshot_file).resolve()
    catalog = load_catalog(snapshot_path)
    result = download_fluxnet_sites(
        snapshot_file=snapshot_path,
        site_ids=site_ids,
        root_dir=layout.root,
        user_info=user_info,
        extract=extract,
        overwrite=overwrite,
    )
    result["catalog_summary"] = summarize_catalog(catalog)
    return result
