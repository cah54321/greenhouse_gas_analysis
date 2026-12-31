"""MCP server：把确定性分析工具暴露给 LLM Agent（stdio 传输）。

运行方式::

    python -m ghg_analysis.orchestration.mcp_server

兼容 mcp 2.x（``MCPServer``）与 mcp 1.x（``FastMCP``）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .tools import dispatch_tool


def _make_server():
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError:  # mcp < 2
        from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore
    return MCPServer(
        name="ghg-carbon-neutrality",
        instructions=(
            "碳中和温室气体源汇分析工具集。所有工具返回 JSON envelope："
            "status/summary/artifacts/data/provenance。LLM 只负责选择工具、传参、"
            "读取摘要与工件路径并解释结果，不直接预测通量数值。"
        ),
    )


def create_server():
    server = _make_server()

    @server.tool(
        name="fluxnet_discover_catalog",
        description="调用 FLUXNET Shuttle 生成可用站点目录快照 CSV。",
    )
    def fluxnet_discover_catalog(
        root_dir: str = "data/raw/fluxnet_shuttle",
        data_hubs: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return dispatch_tool(
            "fluxnet.discover_catalog", {"root_dir": root_dir, "data_hubs": data_hubs}
        )

    @server.tool(
        name="fluxnet_query_catalog",
        description="查询目录快照，返回匹配数量与精简站点记录。",
    )
    def fluxnet_query_catalog(
        snapshot_file: str,
        site_ids: Optional[List[str]] = None,
        data_hubs: Optional[List[str]] = None,
        igbp: Optional[List[str]] = None,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
        name_contains: Optional[str] = None,
        limit: int = 20,
    ) -> Dict[str, Any]:
        return dispatch_tool(
            "fluxnet.query_catalog",
            {
                "snapshot_file": snapshot_file,
                "site_ids": site_ids,
                "data_hubs": data_hubs,
                "igbp": igbp,
                "start_year": start_year,
                "end_year": end_year,
                "name_contains": name_contains,
                "limit": limit,
            },
        )

    @server.tool(
        name="fluxnet_ingest_archives",
        description="导入手动下载的 Shuttle zip，校验解压并生成站点清单。",
    )
    def fluxnet_ingest_archives(
        archive_paths: List[str],
        snapshot_file: str,
        root_dir: str = "data/raw/fluxnet_shuttle",
    ) -> Dict[str, Any]:
        return dispatch_tool(
            "fluxnet.ingest_archives",
            {
                "archive_paths": archive_paths,
                "snapshot_file": snapshot_file,
                "root_dir": root_dir,
            },
        )

    @server.tool(
        name="fluxnet_collect_sites",
        description="一站式发现目录并下载指定站点数据（必须显式给出 site_ids）。",
    )
    def fluxnet_collect_sites(
        site_ids: List[str],
        data_hubs: Optional[List[str]] = None,
        root_dir: str = "data/raw/fluxnet_shuttle",
        snapshot_file: Optional[str] = None,
    ) -> Dict[str, Any]:
        return dispatch_tool(
            "fluxnet.collect_sites",
            {
                "site_ids": site_ids,
                "data_hubs": data_hubs,
                "root_dir": root_dir,
                "snapshot_file": snapshot_file,
            },
        )

    @server.tool(
        name="qc_preprocess",
        description="QC 语义过滤与物理/夜间异常过滤，输出清洗数据与 QC 报告。",
    )
    def qc_preprocess(
        input_csv: str,
        output_dir: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return dispatch_tool(
            "qc.preprocess",
            {"input_csv": input_csv, "output_dir": output_dir, "config": config},
        )

    @server.tool(name="features_build", description="构建特征矩阵与特征字典。")
    def features_build(
        cleaned_path: str,
        output_dir: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return dispatch_tool(
            "features.build",
            {"cleaned_path": cleaned_path, "output_dir": output_dir, "config": config},
        )

    @server.tool(name="modeling_train", description="训练 NEE/GPP/ER 模型并交叉验证。")
    def modeling_train(
        features_path: str,
        output_dir: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return dispatch_tool(
            "modeling.train",
            {"features_path": features_path, "output_dir": output_dir, "config": config},
        )

    @server.tool(name="explain_shap", description="计算 SHAP 重要性与生态学合理性检查。")
    def explain_shap(
        features_path: str,
        model_artifacts_path: str,
        output_dir: str,
        targets: Optional[List[str]] = None,
        model_name: Optional[str] = None,
        max_samples: int = 1000,
    ) -> Dict[str, Any]:
        return dispatch_tool(
            "explain.shap",
            {
                "features_path": features_path,
                "model_artifacts_path": model_artifacts_path,
                "output_dir": output_dir,
                "targets": targets,
                "model_name": model_name,
                "max_samples": max_samples,
            },
        )

    @server.tool(
        name="uncertainty_intervals",
        description="生成共形预测/Bootstrap（可选分位数回归）不确定性区间。",
    )
    def uncertainty_intervals(
        predictions_path: str,
        output_dir: str,
        confidence: float = 0.9,
        methods: Optional[List[str]] = None,
        targets: Optional[List[str]] = None,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        return dispatch_tool(
            "uncertainty.intervals",
            {
                "predictions_path": predictions_path,
                "output_dir": output_dir,
                "confidence": confidence,
                "methods": methods or ["conformal", "bootstrap"],
                "targets": targets,
                "model_name": model_name,
            },
        )

    @server.tool(name="budget_estimate", description="积分 NEE 到日尺度并判定碳源/碳汇。")
    def budget_estimate(
        cleaned_path: str,
        output_dir: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return dispatch_tool(
            "budget.estimate",
            {"cleaned_path": cleaned_path, "output_dir": output_dir, "config": config},
        )

    @server.tool(name="visualization_figures", description="生成预测/区间/SHAP 图表。")
    def visualization_figures(
        output_dir: str = "outputs/figures",
        predictions_path: Optional[str] = None,
        intervals_path: Optional[str] = None,
        shap_summary_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        return dispatch_tool(
            "visualization.figures",
            {
                "output_dir": output_dir,
                "predictions_path": predictions_path,
                "intervals_path": intervals_path,
                "shap_summary_path": shap_summary_path,
            },
        )

    @server.tool(name="report_generate", description="汇总工件生成 Markdown 源汇估算报告。")
    def report_generate(
        artifacts_dir: str,
        output_dir: str,
        figures_dir: Optional[str] = None,
        title: str = "碳中和温室气体源汇估算报告",
    ) -> Dict[str, Any]:
        return dispatch_tool(
            "report.generate",
            {
                "artifacts_dir": artifacts_dir,
                "output_dir": output_dir,
                "figures_dir": figures_dir,
                "title": title,
            },
        )

    @server.tool(
        name="pipeline_run",
        description="对单个站点 CSV 运行完整流水线（QC→特征→建模→SHAP→不确定性→源汇→图表→报告）。",
    )
    def pipeline_run(
        input_csv: str,
        outputs_root: str = "outputs",
        qc_config: Optional[Dict[str, Any]] = None,
        feature_config: Optional[Dict[str, Any]] = None,
        model_settings: Optional[Dict[str, Any]] = None,
        shap_max_samples: int = 1000,
        confidence: float = 0.9,
    ) -> Dict[str, Any]:
        return dispatch_tool(
            "pipeline.run",
            {
                "input_csv": input_csv,
                "outputs_root": outputs_root,
                "qc_config": qc_config,
                "feature_config": feature_config,
                "model_config": model_settings,
                "shap_max_samples": shap_max_samples,
                "confidence": confidence,
            },
        )

    @server.tool(
        name="experiment_multi_site",
        description="批量运行多个站点并汇总对比指标与源汇估算。",
    )
    def experiment_multi_site(
        site_csvs: List[str],
        outputs_root: str = "outputs/experiment",
        model_settings: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return dispatch_tool(
            "experiment.multi_site",
            {
                "site_csvs": site_csvs,
                "outputs_root": outputs_root,
                "model_config": model_settings,
            },
        )

    return server


def main() -> None:
    server = create_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
