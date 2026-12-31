"""DataAgent 后端：FLUXNET Shuttle 数据获取与站点元数据清单。

职责：
- 通过官方 ``fluxnet_shuttle`` 库发现可用数据（目录快照 CSV）；
- 按站点下载数据 zip、校验并安全解压到 ``data/raw/fluxnet_shuttle/``；
- 生成每站点 JSON 清单（sha256、文件列表、来源元数据、provenance）；
- 通过 ``agent`` 中的工具函数以统一 JSON envelope 暴露给 LLM 编排层。

对应文档：docs/CLAUDE.md → DataAgent
"""

from .agent import (
    collect_sites_tool,
    discover_catalog_tool,
    download_sites_tool,
    ingest_archives_tool,
    query_catalog_tool,
)
from .archive import (
    ArchiveInfo,
    describe_extracted_files,
    parse_archive_name,
    parse_data_filename,
    safe_extract_archive,
    sha256_file,
)
from .catalog import (
    SUPPORTED_DATA_HUBS,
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

__all__ = [
    "SUPPORTED_DATA_HUBS",
    "DEFAULT_ROOT_DIR",
    "ArchiveInfo",
    "ShuttleLayout",
    "DataCollectionError",
    "discover_catalog",
    "load_catalog",
    "filter_catalog",
    "summarize_catalog",
    "catalog_records",
    "parse_archive_name",
    "parse_data_filename",
    "sha256_file",
    "safe_extract_archive",
    "describe_extracted_files",
    "download_fluxnet_sites",
    "ingest_local_archives",
    "collect_fluxnet_data",
    "discover_catalog_tool",
    "query_catalog_tool",
    "download_sites_tool",
    "ingest_archives_tool",
    "collect_sites_tool",
]
