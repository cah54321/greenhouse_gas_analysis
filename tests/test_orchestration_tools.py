"""源汇估算、工具注册表、MCP server 与看板辅助函数测试。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ghg_analysis.budget import compute_carbon_budget
from ghg_analysis.orchestration.mcp_server import create_server
from ghg_analysis.orchestration.tools import dispatch_tool, get_tool_spec, list_tool_specs
from ghg_analysis.visualization.streamlit_app import discover_sites, metrics_to_dataframe


def _hourly_df(nee_values, start="2021-01-01"):
    ts = pd.date_range(start, periods=len(nee_values), freq="h")
    return pd.DataFrame({"TIMESTAMP_START": ts, "NEE_VUT_REF": nee_values})


def test_carbon_budget_unit_conversion_and_sink():
    # 24 小时均 NEE = -1 umol m-2 s-1
    df = _hourly_df(np.full(24, -1.0))
    daily, report = compute_carbon_budget(df)
    expected = -1.0 * 12.011e-6 * 3600 * 24
    assert report["sampling_seconds"] == 3600.0
    assert report["expected_periods_per_day"] == 24
    assert report["n_days_valid"] == 1
    assert np.isclose(report["total_net_gC_m2"], expected, rtol=1e-9)
    assert report["classification"] == "碳汇"
    assert report["sink_days"] == 1
    assert daily["coverage"].iloc[0] == 1.0


def test_carbon_budget_source_and_incomplete_day():
    # 第一天 12 条有效（覆盖 50% < 0.75，不计入）；第二天 24 条正通量（碳源）
    values = [1.0] * 12 + [np.nan] * 12 + [2.0] * 24
    df = _hourly_df(values, start="2021-01-01")
    daily, report = compute_carbon_budget(df)
    assert report["n_days_total"] == 2
    assert report["n_days_valid"] == 1
    assert report["classification"] == "碳源"
    assert report["source_days"] == 1
    assert np.isclose(report["total_net_gC_m2"], 2.0 * 12.011e-6 * 3600 * 24)
    assert daily["valid_day"].tolist() == [False, True]
    assert report["warnings"]


def test_tool_registry_and_dispatch():
    specs = list_tool_specs()
    names = {s["name"] for s in specs}
    assert {"fluxnet.discover_catalog", "fluxnet.ingest_archives", "qc.preprocess",
            "modeling.train", "explain.shap", "uncertainty.intervals", "budget.estimate",
            "pipeline.run", "experiment.multi_site"} <= names
    assert get_tool_spec("budget.estimate")["parameters"]["required"]

    env = dispatch_tool("unknown.tool", {})
    assert env["status"] == "error"
    assert "未知工具" in env["summary"]

    env = dispatch_tool("report.generate", {"artifacts_dir": "/tmp/nonexistent_dir_xyz", "output_dir": "/tmp/out_xyz"})
    assert env["status"] == "ok"  # 报告工具在缺少工件时会生成空占位报告


def test_mcp_server_lists_tools():
    server = create_server()

    async def _list():
        return await server.list_tools()

    tools = asyncio.run(_list())
    names = {t.name for t in tools}
    assert len(tools) == 14
    assert {"pipeline_run", "fluxnet_query_catalog", "budget_estimate"} <= names


def test_streamlit_helpers_discover_sites(tmp_path):
    site_dir = tmp_path / "SITE-A"
    art = site_dir / "artifacts"
    art.mkdir(parents=True)
    (art / "model_metrics.json").write_text(
        json.dumps(
            {
                "targets": {
                    "GPP": {
                        "models": {
                            "xgboost": {"oof": {"rmse": 0.5, "mae": 0.3, "r2": 0.9, "mbe": 0.0, "n": 100}}
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    sites = discover_sites(tmp_path)
    assert [s.name for s in sites] == ["SITE-A"]
    df = metrics_to_dataframe(sites[0] / "artifacts")
    assert df.loc[0, "target"] == "GPP"
    assert df.loc[0, "r2"] == 0.9
