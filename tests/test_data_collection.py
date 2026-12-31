"""数据收集模块单元测试（不访问网络，使用临时文件与假 Shuttle 下载器）。"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from ghg_analysis.data_collection import (
    DataCollectionError,
    ShuttleLayout,
    catalog_records,
    discover_catalog_tool,
    download_fluxnet_sites,
    filter_catalog,
    load_catalog,
    parse_archive_name,
    parse_data_filename,
    query_catalog_tool,
    safe_extract_archive,
    sha256_file,
    summarize_catalog,
)
from ghg_analysis.data_collection import downloader

CATALOG_COLUMNS = [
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

ARCHIVE_NAME = "AMF_US-Ha1_FLUXNET_2005-2025_v1.3_r1.zip"
DATA_CSV_NAME = "AMF_US-Ha1_FLUXNET_HH_2005-2025_v1.3_r1.csv"


def _write_snapshot(path: Path) -> Path:
    rows = [
        {
            "data_hub": "AmeriFlux",
            "site_id": "US-Ha1",
            "site_name": "Harvard Forest",
            "location_lat": 42.5378,
            "location_long": -72.1715,
            "igbp": "DBF",
            "network": "AmeriFlux;LTER",
            "team_member_name": "A. Researcher",
            "team_member_role": "PI",
            "team_member_email": "a@example.org",
            "first_year": 2005,
            "last_year": 2025,
            "download_link": "https://example.org/US-Ha1.zip",
            "fluxnet_product_name": ARCHIVE_NAME,
            "product_citation": "Example citation",
            "product_id": "10.0000/example",
            "oneflux_code_version": "1.3",
            "product_source_network": "AMF",
        },
        {
            "data_hub": "ICOS",
            "site_id": "IT-Niv",
            "site_name": "Nivolet",
            "location_lat": 45.5,
            "location_long": 7.5,
            "igbp": "GRA",
            "network": "ICOS",
            "team_member_name": "",
            "team_member_role": "",
            "team_member_email": "",
            "first_year": 2019,
            "last_year": 2024,
            "download_link": "https://example.org/IT-Niv.zip",
            "fluxnet_product_name": "ICOSETC_IT-Niv_FLUXNET_2019-2024_v1.3_r1.zip",
            "product_citation": "Example citation 2",
            "product_id": "10.0000/example2",
            "oneflux_code_version": "1.3",
            "product_source_network": "ICOSETC",
        },
    ]
    import pandas as pd

    pd.DataFrame(rows, columns=CATALOG_COLUMNS).to_csv(path, index=False)
    return path


def _make_archive(path: Path, extra_members: dict[str, bytes] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(DATA_CSV_NAME, "TIMESTAMP_START,NEE_VUT_REF\n2020-01-01 00:00,1.0\n")
        zf.writestr("DATA_POLICY_LICENSE_AND_INSTRUCTIONS.txt", "License")
        for name, content in (extra_members or {}).items():
            zf.writestr(name, content)
    return path


def test_load_filter_and_summarize_catalog(tmp_path):
    snapshot = _write_snapshot(tmp_path / "snapshot.csv")
    catalog = load_catalog(snapshot)

    assert len(catalog) == 2
    assert catalog.loc[0, "data_hub"] == "ameriflux"
    assert int(catalog.loc[0, "first_year"]) == 2005

    filtered = filter_catalog(catalog, data_hubs=["icos"], igbp=["gra"])
    assert filtered["site_id"].tolist() == ["IT-Niv"]

    filtered = filter_catalog(catalog, site_ids=["US-Ha1"], start_year=2020)
    assert filtered["site_id"].tolist() == ["US-Ha1"]

    # 时间覆盖为“区间重叠”语义：与 [start_year, end_year] 有交集即保留
    filtered = filter_catalog(catalog, end_year=2008)
    assert filtered["site_id"].tolist() == ["US-Ha1"]
    filtered = filter_catalog(catalog, end_year=2000)
    assert filtered.empty

    summary = summarize_catalog(catalog)
    assert summary["total_datasets"] == 2
    assert summary["sites"] == 2
    assert summary["by_data_hub"] == {"ameriflux": 1, "icos": 1}
    assert summary["year_range"] == [2005, 2025]

    records = catalog_records(catalog, limit=1)
    assert records[0]["site_id"] == "US-Ha1"


def test_parse_archive_and_data_filename():
    info = parse_archive_name(ARCHIVE_NAME)
    assert info is not None
    assert info.site_id == "US-Ha1"
    assert (info.first_year, info.last_year) == (2005, 2025)
    assert info.version == "v1.3"
    assert info.run == "r1"
    assert parse_archive_name("random.zip") is None

    parsed = parse_data_filename(DATA_CSV_NAME)
    assert parsed is not None
    assert parsed["site_id"] == "US-Ha1"
    assert parsed["resolution"] == "HH"

    legacy = parse_data_filename("FLX_CN-HaM_FLUXNET2015_SUBSET_HH_2002-2005_1-4.csv")
    assert legacy is not None
    assert legacy["site_id"] == "CN-HaM"
    assert legacy["resolution"] == "HH"


def test_safe_extract_archive_rejects_traversal(tmp_path):
    archive = _make_archive(tmp_path / "evil.zip", {"../escape.txt": b"oops"})
    with pytest.raises(DataCollectionError, match="路径穿越"):
        safe_extract_archive(archive, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_and_skip_existing(tmp_path):
    archive = _make_archive(tmp_path / "ok.zip")
    out = tmp_path / "site"
    first = safe_extract_archive(archive, out)
    assert len(first.extracted) == 2
    assert (out / DATA_CSV_NAME).exists()

    second = safe_extract_archive(archive, out, overwrite=False)
    assert second.extracted == []
    assert len(second.skipped) == 2


def test_download_fluxnet_sites_with_fake_shuttle(tmp_path, monkeypatch):
    snapshot = _write_snapshot(tmp_path / "snapshot.csv")
    root = tmp_path / "shuttle_root"

    def fake_download(snapshot_file, site_ids, archives_dir, user_info=None):
        archive = _make_archive(archives_dir / ARCHIVE_NAME)
        return [str(archive)]

    monkeypatch.setattr(downloader, "_call_shuttle_download", fake_download)

    result = download_fluxnet_sites(
        snapshot_file=snapshot,
        site_ids=["US-Ha1"],
        root_dir=root,
        user_info={"ameriflux": {"user_email": "x@example.org"}},
    )

    assert result["requested_sites"] == ["US-Ha1"]
    assert result["missing_sites"] == []
    assert result["errors"] == []
    assert len(result["downloaded"]) == 1

    item = result["downloaded"][0]
    archive_path = Path(item["archive_path"])
    assert item["sha256"] == hashlib.sha256(archive_path.read_bytes()).hexdigest()
    assert sha256_file(archive_path) == item["sha256"]

    extracted_csv = Path(item["extracted_dir"]) / DATA_CSV_NAME
    assert extracted_csv.exists()

    manifest = json.loads(Path(item["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["site_id"] == "US-Ha1"
    assert manifest["metadata"]["site_name"] == "Harvard Forest"
    assert manifest["archive"]["parsed"]["version"] == "v1.3"
    assert manifest["provenance"]["user_info_provided"] is True
    file_names = {f["name"] for f in manifest["extracted"]["files"]}
    assert DATA_CSV_NAME in file_names
    csv_entry = next(f for f in manifest["extracted"]["files"] if f["name"] == DATA_CSV_NAME)
    assert csv_entry["data_file"]["resolution"] == "HH"

    layout = ShuttleLayout.from_root(root)
    assert (layout.manifests_dir / "US-Ha1.json").exists()


def test_download_rejects_unknown_or_empty_sites(tmp_path):
    snapshot = _write_snapshot(tmp_path / "snapshot.csv")
    with pytest.raises(DataCollectionError, match="不能为空"):
        download_fluxnet_sites(snapshot, [], root_dir=tmp_path / "root")
    with pytest.raises(DataCollectionError, match="不存在的站点"):
        download_fluxnet_sites(snapshot, ["XX-Nope"], root_dir=tmp_path / "root")


def test_query_catalog_tool_envelope(tmp_path):
    snapshot = _write_snapshot(tmp_path / "snapshot.csv")
    env = query_catalog_tool(snapshot, data_hubs=["ameriflux"], limit=5)
    assert env["status"] == "ok"
    assert env["tool"] == "fluxnet.query_catalog"
    assert env["data"]["summary"]["total_datasets"] == 1
    assert env["data"]["records"][0]["site_id"] == "US-Ha1"
    assert env["artifacts"]["snapshot_file"] == snapshot.resolve().as_posix()

    error_env = query_catalog_tool(tmp_path / "missing.csv")
    assert error_env["status"] == "error"
    assert "不存在" in error_env["error"]["message"]


def test_discover_tool_error_is_wrapped(monkeypatch):
    def boom(*args, **kwargs):
        raise DataCollectionError("模拟网络失败")

    monkeypatch.setattr(
        "ghg_analysis.data_collection.agent.discover_catalog", boom
    )
    env = discover_catalog_tool(root_dir="/tmp/unused")
    assert env["status"] == "error"
    assert "模拟网络失败" in env["error"]["message"]
