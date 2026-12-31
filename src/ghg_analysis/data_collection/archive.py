"""FLUXNET 压缩包校验、安全解压与文件名解析。"""

from __future__ import annotations

import hashlib
import re
import shutil
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .errors import DataCollectionError

# Shuttle 下载文件名：
# <network>_<site_id>_FLUXNET_<first>-<last>_<version>_<run>.zip
ARCHIVE_NAME_RE = re.compile(
    r"^(?P<network>[A-Za-z0-9]+)_(?P<site_id>[A-Z]{2}-[A-Za-z0-9]+)_FLUXNET_"
    r"(?P<first_year>\d{4})-(?P<last_year>\d{4})_(?P<version>v[\d.]+)_(?P<run>r\d+)\.zip$"
)

# 兼容 ONEFlux 产物与 FLUXNET2015 传统命名
# 例：AMF_US-Ha1_FLUXNET_HH_2005-2025_v1.3_r1.csv
#     FLX_CN-HaM_FLUXNET2015_SUBSET_HH_2002-2005_1-4.csv
DATA_CSV_RE = re.compile(
    r"^(?:FLX_)?(?P<network>[A-Za-z0-9]+)_(?P<site_id>[A-Z]{2}-[A-Za-z0-9]+)_.*?"
    r"(?P<resolution>HH|HR|DD|MM|WW)_(?P<first_year>\d{4})-(?P<last_year>\d{4})",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ArchiveInfo:
    """从 Shuttle 下载的压缩包文件名中解析出的元信息。"""

    network: str
    site_id: str
    first_year: int
    last_year: int
    version: str
    run: str


@dataclass
class ExtractionResult:
    """解压结果。"""

    dest_dir: Path
    files: List[Path]
    extracted: List[Path]
    skipped: List[Path]


def parse_archive_name(filename: Union[str, Path]) -> Optional[ArchiveInfo]:
    """解析压缩包文件名；不符合 Shuttle 命名约定时返回 None。"""
    name = Path(filename).name
    match = ARCHIVE_NAME_RE.match(name)
    if not match:
        return None
    g = match.groupdict()
    return ArchiveInfo(
        network=g["network"],
        site_id=g["site_id"],
        first_year=int(g["first_year"]),
        last_year=int(g["last_year"]),
        version=g["version"],
        run=g["run"],
    )


def parse_data_filename(filename: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """解析解压后数据 CSV 的文件名（站点、分辨率、年份范围）。"""
    name = Path(filename).name
    match = DATA_CSV_RE.match(name)
    if not match:
        return None
    g = match.groupdict()
    return {
        "network": g["network"],
        "site_id": g["site_id"],
        "resolution": g["resolution"].upper(),
        "first_year": int(g["first_year"]),
        "last_year": int(g["last_year"]),
    }


def sha256_file(path: Union[str, Path], chunk_size: int = 1024 * 1024) -> str:
    """计算文件 SHA256。"""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_archive(archive_path: Union[str, Path]) -> zipfile.ZipFile:
    """确认文件是合法 zip 并返回打开的 ZipFile。"""
    path = Path(archive_path)
    if not path.exists():
        raise DataCollectionError(f"压缩包不存在：{path}")
    if not zipfile.is_zipfile(path):
        raise DataCollectionError(f"不是合法的 zip 压缩包：{path}")
    return zipfile.ZipFile(path, "r")


def _safe_target(dest_root: Path, member_name: str) -> Path:
    """计算成员的安全目标路径，阻止路径穿越与绝对路径。"""
    if not member_name or member_name.endswith("/"):
        target = (dest_root / member_name).resolve()
        if not target.is_relative_to(dest_root):
            raise DataCollectionError(f"压缩包包含不安全路径：{member_name!r}")
        return target
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise DataCollectionError(f"压缩包包含绝对路径成员：{member_name!r}")
    target = (dest_root / normalized).resolve()
    if not target.is_relative_to(dest_root):
        raise DataCollectionError(f"压缩包包含路径穿越成员：{member_name!r}")
    return target


def safe_extract_archive(
    archive_path: Union[str, Path],
    dest_dir: Union[str, Path],
    overwrite: bool = False,
) -> ExtractionResult:
    """安全解压 zip 到指定目录（阻止 zip-slip 与符号链接成员）。"""
    archive_path = Path(archive_path)
    dest_root = Path(dest_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    files: List[Path] = []
    extracted: List[Path] = []
    skipped: List[Path] = []

    with validate_archive(archive_path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise DataCollectionError(f"压缩包校验失败，损坏成员：{bad}")
        for member in zf.infolist():
            target = _safe_target(dest_root, member.filename)
            # 拒绝符号链接成员
            mode = member.external_attr >> 16
            if mode and stat.S_ISLNK(mode):
                raise DataCollectionError(f"压缩包包含符号链接成员：{member.filename!r}")
            if member.is_dir() or member.filename.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            files.append(target)
            if target.exists() and not overwrite:
                skipped.append(target)
                continue
            with zf.open(member, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted.append(target)

    return ExtractionResult(dest_dir=dest_root, files=files, extracted=extracted, skipped=skipped)


def describe_extracted_files(site_dir: Union[str, Path]) -> List[Dict[str, Any]]:
    """列出站点目录内的文件及其解析出的数据元信息。"""
    root = Path(site_dir)
    if not root.exists():
        return []
    described: List[Dict[str, Any]] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        info: Dict[str, Any] = {
            "name": rel,
            "size_bytes": path.stat().st_size,
        }
        parsed = parse_data_filename(path.name)
        if parsed:
            info["data_file"] = parsed
        described.append(info)
    return described
