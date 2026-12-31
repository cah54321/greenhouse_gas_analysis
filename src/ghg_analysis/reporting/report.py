"""ReportAgent 后端：汇总上游工件，生成可追溯的 Markdown 源汇估算报告。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ghg_analysis import __version__
from ghg_analysis.utils.envelope import error_envelope, success_envelope


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _md_table(headers: List[str], rows: List[List[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(lines)


def generate_report_file(
    artifacts_dir: Union[str, Path],
    output_dir: Union[str, Path],
    figures_dir: Optional[Union[str, Path]] = None,
    title: str = "碳中和温室气体源汇估算报告",
    target_names: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """读取 artifacts 目录中的各步骤 JSON/工件并生成 report.md。"""
    art = Path(artifacts_dir).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {"NEE": "净生态系统交换量 NEE", "GPP": "总初级生产力 GPP", "ER": "生态系统呼吸 ER"}
    if target_names:
        names.update(target_names)

    qc = _load_json(art / "qc_report.json")
    feature_dict = _load_json(art / "feature_dictionary.json")
    metrics = _load_json(art / "model_metrics.json")
    shap = _load_json(art / "shap_summary.json")
    uncertainty = _load_json(art / "uncertainty_report.json")
    budget = _load_json(art / "carbon_budget.json")

    lines: List[str] = [
        f"# {title}",
        "",
        f"- 生成时间（UTC）：{datetime.now(timezone.utc).isoformat()}",
        f"- 工具版本：ghg-analysis {__version__}",
        "- 通量符号约定：NEE 负值表示生态系统净吸收（碳汇），正值表示净排放（碳源）；通量单位 umol m-2 s-1。",
        "",
    ]

    # 1. 数据与 QC
    lines.append("## 1. 数据与质量控制")
    if qc:
        target_stats = qc.get("target_stats", {})
        lines.extend(
            [
                f"- 输入行数：{qc.get('input_rows')}，QC 后保留：{qc.get('output_rows')}",
                f"- QC 编码方式：{qc.get('qc_scheme_used')}（{qc.get('qc_rule')}）",
                f"- QC 配置阈值：{qc.get('config', {}).get('qc_threshold')}，"
                f"flag 上限：{qc.get('config', {}).get('max_qc_flag')}",
                f"- 解析到的目标列：{qc.get('resolved_targets')}",
                "",
            ]
        )
        if target_stats:
            rows = [
                [names.get(t, t), info.get("column"), info.get("non_null"), info.get("missing_ratio"), info.get("mean")]
                for t, info in target_stats.items()
            ]
            lines.append(_md_table(["目标", "列名", "有效样本", "缺失比例", "均值"], rows))
            lines.append("")
    else:
        lines.append("（未找到 qc_report.json）")
        lines.append("")

    # 2. 特征
    lines.append("## 2. 特征工程")
    if feature_dict:
        feat_names = list(feature_dict.get("features", {}).keys())
        lines.append(f"- 特征数量：{len(feat_names)}")
        lines.append(f"- 特征列表：{', '.join(feat_names)}")
        lines.append("")
    else:
        lines.append("（未找到 feature_dictionary.json）")
        lines.append("")

    # 3. 建模
    lines.append("## 3. 建模与交叉验证")
    if metrics and metrics.get("targets"):
        rows = []
        for target, tinfo in metrics["targets"].items():
            if tinfo.get("skipped"):
                rows.append([names.get(target, target), "skipped", "-", "-", "-", tinfo.get("reason")])
                continue
            for model_name, minfo in tinfo.get("models", {}).items():
                fm = minfo.get("fold_mean", {})
                oof = minfo.get("oof", {})
                rows.append(
                    [
                        names.get(target, target),
                        model_name,
                        round(fm.get("rmse", float("nan")), 4),
                        round(fm.get("r2", float("nan")), 4),
                        round(oof.get("r2", float("nan")), 4),
                        oof.get("n"),
                    ]
                )
        lines.append("跨年份交叉验证 OOF 指标（RMSE / R2 / MAE / MBE 见 `model_metrics.json`）：")
        lines.append("")
        lines.append(_md_table(["目标", "模型", "CV RMSE", "CV R2", "OOF R2", "样本数"], rows))
        lines.append("")
    else:
        lines.append("（未找到 model_metrics.json）")
        lines.append("")

    # 4. 可解释性
    lines.append("## 4. SHAP 可解释性与生态学合理性")
    if shap and shap.get("targets"):
        for target, info in shap["targets"].items():
            top = info.get("top_features", [])[:5]
            top_str = ", ".join(f"{f['feature']}({f['mean_abs_shap']:.3g})" for f in top)
            lines.append(f"### {names.get(target, target)}（模型：{info.get('model')}）")
            lines.append(f"- 主要贡献特征：{top_str}")
            checks = info.get("ecological_checks", [])
            if checks:
                rows = [
                    [c["feature"], c["expected_sign"], round(c["observed_rho"], 3) if c.get("observed_rho") is not None else None, c["status"], c["message"]]
                    for c in checks
                ]
                lines.append("")
                lines.append(_md_table(["特征", "先验方向", "观测 Spearman rho", "状态", "说明"], rows))
            lines.append("")
    else:
        lines.append("（未找到 shap_summary.json）")
        lines.append("")

    # 5. 不确定性
    lines.append("## 5. 预测不确定性")
    if uncertainty and uncertainty.get("groups"):
        rows = []
        for group, info in uncertainty["groups"].items():
            for method, stats in info.get("methods", {}).items():
                rows.append(
                    [
                        group,
                        method,
                        stats.get("nominal_coverage"),
                        round(stats["empirical_coverage_eval"], 4) if stats.get("empirical_coverage_eval") is not None else None,
                        round(stats["mean_interval_width"], 4) if stats.get("mean_interval_width") is not None else None,
                    ]
                )
        lines.append(_md_table(["目标__模型", "方法", "名义置信度", "评估覆盖率", "平均区间宽度"], rows))
        lines.append("")
    else:
        lines.append("（未找到 uncertainty_report.json）")
        lines.append("")

    # 6. 源汇估算
    lines.append("## 6. 源汇估算（观测 NEE 积分）")
    if budget:
        total = budget.get("total_net_gC_m2")
        total_txt = "N/A" if total is None else f"{total:.1f} gC m-2"
        lines.extend(
            [
                f"- 目标列：{budget.get('config', {}).get('target_column')}；采样间隔：{budget.get('sampling_seconds')} 秒",
                f"- 有效积分日：{budget.get('n_days_valid')}/{budget.get('n_days_total')}"
                f"（有效日占比 {budget.get('valid_day_fraction')}）",
                f"- 净通量总量：{total_txt}，均值：{budget.get('mean_daily_gC_m2_d')} gC m-2 d-1",
                f"- 碳源日 / 碳汇日：{budget.get('source_days')} / {budget.get('sink_days')}",
                f"- **阶段判定：{budget.get('classification')}**（负 NEE 为吸收，正值判定为碳源、负值判定为碳汇）",
            ]
        )
        for w in budget.get("warnings", []):
            lines.append(f"- ⚠️ {w}")
        monthly = budget.get("monthly", [])
        if monthly:
            lines.append("")
            rows = [[m.get("month"), round(m.get("carbon_g_m2", 0.0), 2), m.get("valid_days")] for m in monthly]
            lines.append(_md_table(["月份", "净通量 (gC m-2)", "有效积分日"], rows))
        lines.append("")
    else:
        lines.append("（未找到 carbon_budget.json）")
        lines.append("")

    # 7. 图表
    fig_paths: List[str] = []
    if figures_dir:
        fdir = Path(figures_dir).resolve()
        if fdir.exists():
            fig_paths = sorted(p.as_posix() for p in fdir.glob("*.png"))
    if fig_paths:
        lines.append("## 7. 图表")
        for path in fig_paths:
            lines.append(f"- `{path}`")
        lines.append("")

    # 8. 工件与 provenance
    lines.append("## 8. 工件与可追溯性")
    for name in sorted(p.name for p in art.iterdir()) if art.exists() else []:
        lines.append(f"- `{(art / name).as_posix()}`")
    lines.append("")

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {"report_path": report_path, "figures": fig_paths}


def generate_report_tool(
    artifacts_dir: Union[str, Path],
    output_dir: Union[str, Path],
    figures_dir: Optional[Union[str, Path]] = None,
    title: str = "碳中和温室气体源汇估算报告",
) -> Dict[str, Any]:
    """ReportAgent 工具：返回统一 JSON envelope。"""
    tool = "report.generate"
    try:
        result = generate_report_file(artifacts_dir, output_dir, figures_dir=figures_dir, title=title)
        return success_envelope(
            tool=tool,
            summary=f"报告已生成：{result['report_path'].as_posix()}（引用 {len(result['figures'])} 张图）。",
            artifacts={"report": result["report_path"].as_posix(), "figures": result["figures"]},
            data={"report_path": result["report_path"].as_posix()},
            provenance={"artifacts_dir": str(Path(artifacts_dir).resolve())},
        )
    except Exception as exc:  # noqa: BLE001
        return error_envelope(tool, str(exc), type(exc).__name__)
