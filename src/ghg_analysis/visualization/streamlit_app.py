"""Streamlit 交互看板：展示站点 QC、指标、SHAP、不确定性与源汇估算报告。

启动方式::

    streamlit run src/ghg_analysis/visualization/streamlit_app.py

默认读取 ``outputs/experiment`` 下各站点输出，也支持切换为单站点输出目录。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

DEFAULT_OUTPUTS_ROOT = Path("outputs/experiment")


def discover_sites(outputs_root: Path) -> List[Path]:
    """查找包含 artifacts/model_metrics.json 的站点输出目录。"""
    root = Path(outputs_root)
    if not root.exists():
        return []
    candidates = []
    if (root / "artifacts" / "model_metrics.json").exists():
        candidates.append(root)
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "artifacts" / "model_metrics.json").exists():
            candidates.append(child)
    return candidates


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def metrics_to_dataframe(artifacts_dir: Path) -> pd.DataFrame:
    doc = load_json(artifacts_dir / "model_metrics.json") or {}
    rows = []
    for target, tinfo in doc.get("targets", {}).items():
        if tinfo.get("skipped"):
            continue
        for model_name, minfo in tinfo.get("models", {}).items():
            oof = minfo.get("oof", {})
            rows.append(
                {
                    "target": target,
                    "model": model_name,
                    "rmse": oof.get("rmse"),
                    "mae": oof.get("mae"),
                    "r2": oof.get("r2"),
                    "mbe": oof.get("mbe"),
                    "n": oof.get("n"),
                }
            )
    return pd.DataFrame(rows)


def uncertainty_to_dataframe(artifacts_dir: Path) -> pd.DataFrame:
    doc = load_json(artifacts_dir / "uncertainty_report.json") or {}
    rows = []
    for group, info in doc.get("groups", {}).items():
        for method, stats in info.get("methods", {}).items():
            rows.append(
                {
                    "group": group,
                    "method": method,
                    "nominal": stats.get("nominal_coverage"),
                    "coverage_eval": stats.get("empirical_coverage_eval"),
                    "mean_width": stats.get("mean_interval_width"),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="碳中和温室气体源汇分析", layout="wide")
    st.title("碳中和温室气体源汇分析看板")

    root_str = st.sidebar.text_input("输出根目录", str(DEFAULT_OUTPUTS_ROOT))
    sites = discover_sites(Path(root_str))
    if not sites:
        st.warning(f"在 {root_str} 下未找到站点输出（需要 artifacts/model_metrics.json）。")
        return
    site = st.sidebar.selectbox("选择站点", sites, format_func=lambda p: p.name)
    artifacts = site / "artifacts"
    figures = site / "figures"
    reports = site / "reports"

    qc = load_json(artifacts / "qc_report.json")
    budget = load_json(artifacts / "carbon_budget.json")
    shap = load_json(artifacts / "shap_summary.json")

    tabs = st.tabs(["概览与指标", "源汇估算", "SHAP 解释", "不确定性", "图表", "报告"])

    with tabs[0]:
        if qc:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("输入行数", qc.get("input_rows"))
            c2.metric("QC 后行数", qc.get("output_rows"))
            c3.metric("QC 模式", str(qc.get("qc_scheme_used")))
            c4.metric("目标列", ", ".join((qc.get("resolved_targets") or {}).values()))
        df = metrics_to_dataframe(artifacts)
        if not df.empty:
            st.subheader("交叉验证 OOF 指标")
            st.dataframe(df, use_container_width=True)
        preds_path = artifacts / "predictions.parquet"
        if preds_path.exists():
            preds = pd.read_parquet(preds_path)
            target = st.selectbox("预测图目标", sorted(preds["target"].unique()))
            model = st.selectbox("模型", sorted(preds[preds["target"] == target]["model"].unique()))
            sub = preds[(preds["target"] == target) & (preds["model"] == model)].head(500)
            st.line_chart(sub.set_index("TIMESTAMP_START")[["y_true", "y_pred"]] if "TIMESTAMP_START" in sub.columns else sub[["y_true", "y_pred"]])

    with tabs[1]:
        if budget:
            c1, c2, c3 = st.columns(3)
            c1.metric("阶段判定", str(budget.get("classification")))
            c2.metric("净通量 (gC m-2)", f"{budget.get('total_net_gC_m2'):.1f}" if budget.get("total_net_gC_m2") is not None else "N/A")
            c3.metric("有效日占比", f"{budget.get('valid_day_fraction', 0):.1%}")
            for w in budget.get("warnings", []):
                st.warning(w)
            daily_path = artifacts / "carbon_budget_daily.csv"
            if daily_path.exists():
                daily = pd.read_csv(daily_path)
                st.subheader("日尺度碳通量 (gC m-2 d-1)")
                st.line_chart(daily.set_index("date")[["carbon_g_m2_valid"]].dropna())
        else:
            st.info("未找到 carbon_budget.json")

    with tabs[2]:
        if shap and shap.get("targets"):
            for target, info in shap["targets"].items():
                st.subheader(f"{target}（模型：{info.get('model')}）")
                st.dataframe(pd.DataFrame(info.get("top_features", [])), use_container_width=True)
                checks = info.get("ecological_checks", [])
                if checks:
                    st.dataframe(pd.DataFrame(checks), use_container_width=True)
                importance_csv = info.get("importance_csv")
                if importance_csv and Path(importance_csv).exists():
                    st.dataframe(pd.read_csv(importance_csv).head(15), use_container_width=True)
        else:
            st.info("未找到 shap_summary.json")

    with tabs[3]:
        udf = uncertainty_to_dataframe(artifacts)
        if not udf.empty:
            st.dataframe(udf, use_container_width=True)
        else:
            st.info("未找到 uncertainty_report.json")

    with tabs[4]:
        pngs = sorted(figures.glob("*.png")) if figures.exists() else []
        if pngs:
            selected = st.multiselect("选择图表", pngs, default=pngs[:2], format_func=lambda p: p.name)
            for p in selected:
                st.image(str(p), caption=p.name, use_container_width=True)
        else:
            st.info("未找到图表")

    with tabs[5]:
        report_path = reports / "report.md"
        if report_path.exists():
            st.markdown(report_path.read_text(encoding="utf-8"))
        else:
            st.info("未找到 reports/report.md")


if __name__ == "__main__":
    main()
