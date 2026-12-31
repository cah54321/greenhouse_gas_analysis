"""预处理 → 特征 → 建模 → SHAP → 不确定性 → 可视化 → 报告的端到端测试。

使用确定性合成 FLUXNET 风格数据，不依赖网络与真实站点下载。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ghg_analysis.explainability import explain_models_tool
from ghg_analysis.features import build_features_tool
from ghg_analysis.modeling import train_models_tool
from ghg_analysis.orchestration import run_pipeline
from ghg_analysis.preprocessing import QCConfig, apply_qc, preprocess_fluxnet_tool
from ghg_analysis.uncertainty import uncertainty_intervals_tool


@pytest.fixture()
def synthetic_fluxnet_csv(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    # 两年逐小时（17568 行）
    ts = pd.date_range("2020-01-01 00:00", "2021-12-31 23:00", freq="h")
    n = len(ts)
    hour = ts.hour.to_numpy() + ts.minute.to_numpy() / 60.0
    doy = ts.dayofyear.to_numpy().astype(float)
    daylight = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    season = 0.5 + 0.5 * np.sin(2 * np.pi * (doy - 100) / 365.0)

    sw = daylight * (150 + 250 * season) + rng.normal(0, 10, n)
    sw = np.clip(sw, 0, None)
    ta = 8 + 12 * season + 5 * np.sin(2 * np.pi * (hour - 14) / 24.0) + rng.normal(0, 0.8, n)
    rh = np.clip(70 - 10 * daylight + rng.normal(0, 5, n), 20, 100)
    vpd = 0.6108 * np.exp(17.27 * ta / (ta + 237.3)) * (1 - rh / 100) * 10
    vpd = np.clip(vpd, 0, None)
    precip = rng.exponential(0.05, n) * (rng.random(n) < 0.05)
    ws = np.clip(rng.normal(2.5, 0.8, n), 0.1, None)
    swc = np.clip(30 + 0.2 * precip * 10 + rng.normal(0, 1, n), 5, 60)
    ts_soil = ta - 2 + rng.normal(0, 0.5, n)

    light_norm = sw / np.maximum(sw.max(), 1.0)
    gpp = 18 * light_norm * (0.4 + 0.9 * season) * np.clip(1 - 0.03 * vpd, 0.2, 1.0)
    gpp = np.clip(gpp + rng.normal(0, 0.8, n), 0, None)
    er = 2.0 + 0.12 * ta + 0.8 * season + rng.normal(0, 0.5, n)
    er = np.clip(er, 0, None)
    nee = er - gpp + rng.normal(0, 0.6, n)

    df = pd.DataFrame(
        {
            "TIMESTAMP_START": ts.strftime("%Y%m%d%H%M"),
            "TIMESTAMP_END": (ts + pd.Timedelta(hours=1)).strftime("%Y%m%d%H%M"),
            "TA_F": ta,
            "TA_F_QC": rng.choice([0.5, 1.0], size=n, p=[0.03, 0.97]),
            "SW_IN_F": sw,
            "SW_IN_F_QC": rng.choice([0.5, 1.0], size=n, p=[0.02, 0.98]),
            "VPD_F": vpd,
            "RH": rh,
            "P_F": precip,
            "WS_F": ws,
            "SWC_F_MDS_1": swc,
            "TS_F_MDS_1": ts_soil,
            "NEE_VUT_REF": nee,
            "NEE_VUT_REF_QC": rng.choice([0.5, 1.0], size=n, p=[0.05, 0.95]),
            "GPP_NT_VUT_REF": gpp,
            "GPP_NT_VUT_REF_QC": rng.choice([0.5, 1.0], size=n, p=[0.05, 0.95]),
            "RECO_NT_VUT_REF": er,
            "RECO_NT_VUT_REF_QC": rng.choice([0.5, 1.0], size=n, p=[0.05, 0.95]),
        }
    )
    # 注入缺失哨兵与少量完全缺失目标的行
    df.loc[rng.choice(n, 30, replace=False), "TA_F"] = -9999.0
    df.loc[rng.choice(n, 20, replace=False), "SW_IN_F"] = -9999.0
    all_missing_idx = rng.choice(n, 5, replace=False)
    for col in ("NEE_VUT_REF", "GPP_NT_VUT_REF", "RECO_NT_VUT_REF"):
        df.loc[all_missing_idx, col] = -9999.0

    path = tmp_path / "FLX_TEST_HH.csv"
    df.to_csv(path, index=False)
    return path


def test_qc_masks_sentinel_and_low_qc_flags(synthetic_fluxnet_csv):
    from ghg_analysis.preprocessing import load_fluxnet_csv

    raw = load_fluxnet_csv(synthetic_fluxnet_csv)
    assert raw["TA_F"].isna().sum() >= 30
    cleaned, report = apply_qc(raw, QCConfig(qc_threshold=0.8))
    assert cleaned["TA_F"].isna().sum() >= 30
    assert report["resolved_targets"]["NEE"] == "NEE_VUT_REF"
    assert report["variables"]["TA_F"]["masked_by_qc"] > 0
    # 低 QC (0.5 < 0.8) 的目标值应被掩蔽
    assert cleaned["NEE_VUT_REF"].notna().sum() < raw["NEE_VUT_REF"].notna().sum()
    assert report["output_rows"] == len(cleaned)
    # 所有目标均缺失的 5 行应被删除
    assert report["rows_dropped_all_targets_missing"] >= 5


def test_qc_flag_scheme_matches_real_fluxnet_semantics():
    """真实 FLUXNET/ONEFlux 的 *_QC 为整数等级：0=实测 1=好插补 2=中 3=差。"""
    df = pd.DataFrame(
        {
            "TIMESTAMP_START": ["202101010000", "202101010030", "202101010100", "202101010130"],
            "TA_F": [1.0, 2.0, 3.0, 4.0],
            "TA_F_QC": [0, 1, 2, 3],
            "NEE_VUT_REF": [0.5, 0.6, 0.7, 0.8],
            "NEE_VUT_REF_QC": [0, 1, 2, 3],
            "GPP_NT_VUT_REF": [0.0, 1.0, 1.0, 0.0],
        }
    )
    cleaned, report = apply_qc(df, QCConfig(qc_threshold=0.8, qc_scheme="auto", max_qc_flag=1))
    assert report["qc_scheme_used"] == "flag"
    assert report["variables"]["TA_F"]["valid_after"] == 2
    assert report["variables"]["NEE_VUT_REF"]["valid_after"] == 2
    # 0 和 1 均保留，2/3 被置为 NaN
    assert cleaned["TA_F"].notna().tolist() == [True, True, False, False]
    assert cleaned["NEE_VUT_REF"].notna().tolist() == [True, True, False, False]
    # GPP 无 QC 列，不受影响
    assert cleaned["GPP_NT_VUT_REF"].notna().all()


def test_qc_physical_ranges_and_night_lower_bounds():
    df = pd.DataFrame(
        {
            "TIMESTAMP_START": ["202101010000", "202101010030", "202101010100", "202101010130"],
            "NIGHT": [1, 1, 0, 0],
            "NEE_VUT_REF": [-30.0, 2.0, -30.0, 100.0],
            "GPP_DT_VUT_REF": [0.0, 5.0, 12.0, 5.0],
        }
    )
    cfg = QCConfig(
        target_columns={"NEE": "NEE_VUT_REF", "GPP": "GPP_DT_VUT_REF"},
        value_ranges={"NEE_VUT_REF": [-80, 60]},
        night_lower_bounds={"NEE_VUT_REF": -5.0},
    )
    cleaned, report = apply_qc(df, cfg)
    # 第 0 行夜间 -30 被夜间下界过滤；第 3 行 100 超出物理范围
    assert cleaned["NEE_VUT_REF"].isna().tolist() == [True, False, False, True]
    assert report["physical_qc"]["night_lower_bounds"]["NEE_VUT_REF"]["masked"] == 1
    assert report["physical_qc"]["value_ranges"]["NEE_VUT_REF"]["masked"] == 1


def test_features_include_temporal_and_dictionary(synthetic_fluxnet_csv, tmp_path):
    qc_env = preprocess_fluxnet_tool(synthetic_fluxnet_csv, tmp_path / "artifacts")
    assert qc_env["status"] == "ok"
    feat_env = build_features_tool(qc_env["artifacts"]["cleaned_data"], tmp_path / "artifacts")
    assert feat_env["status"] == "ok"
    feat_path = Path(feat_env["artifacts"]["features"])
    df = pd.read_parquet(feat_path)
    for col in ("hour_sin", "hour_cos", "doy_sin", "doy_cos", "TA_F", "SW_IN_F", "VPD_F"):
        assert col in df.columns
    dictionary = json.loads(Path(feat_env["artifacts"]["feature_dictionary"]).read_text(encoding="utf-8"))
    assert "hour_sin" in dictionary["features"]
    assert dictionary["targets"]["NEE"] == "NEE_VUT_REF"


def test_full_pipeline_end_to_end(synthetic_fluxnet_csv, tmp_path):
    outputs_root = tmp_path / "outputs"
    env = run_pipeline(
        synthetic_fluxnet_csv,
        outputs_root=outputs_root,
        qc_config={"qc_threshold": 0.8},
        model_config={
            "models": ["random_forest", "xgboost"],
            "cv_folds": 2,
            "rf_n_estimators": 8,
            "xgb_n_estimators": 20,
            "xgb_max_depth": 3,
            "xgb_learning_rate": 0.2,
        },
        shap_max_samples=80,
        confidence=0.9,
        uncertainty_methods=("conformal", "bootstrap"),
    )
    assert env["status"] == "ok", env.get("error")
    assert [s["step"] for s in env["data"]["steps"]] == [
        "preprocessing",
        "features",
        "modeling",
        "explainability",
        "uncertainty",
        "budget",
        "visualization",
        "reporting",
    ]
    assert all(s["status"] == "ok" for s in env["data"]["steps"])

    artifacts = outputs_root / "artifacts"
    for name in (
        "cleaned_fluxnet.parquet",
        "qc_report.json",
        "features.parquet",
        "feature_dictionary.json",
        "model_metrics.json",
        "model_artifacts.json",
        "predictions.parquet",
        "shap_summary.json",
        "uncertainty_intervals.parquet",
        "uncertainty_report.json",
        "carbon_budget.json",
        "carbon_budget_daily.csv",
        "pipeline_manifest.json",
    ):
        assert (artifacts / name).exists(), name

    # 建模指标：合成数据信号较强，验证 R2 合理
    metrics = json.loads((artifacts / "model_metrics.json").read_text(encoding="utf-8"))
    for target in ("NEE", "GPP", "ER"):
        model_metrics = metrics["targets"][target]["models"]
        assert {"random_forest", "xgboost"} <= set(model_metrics)
        for info in model_metrics.values():
            assert np.isfinite(info["oof"]["rmse"])
            assert info["oof"]["n"] > 1000
    assert metrics["targets"]["GPP"]["models"]["xgboost"]["oof"]["r2"] > 0.5

    # 预测与 SHAP
    preds = pd.read_parquet(artifacts / "predictions.parquet")
    assert {"NEE", "GPP", "ER"} <= set(preds["target"])
    shap_summary = json.loads((artifacts / "shap_summary.json").read_text(encoding="utf-8"))
    for target in ("NEE", "GPP", "ER"):
        info = shap_summary["targets"][target]
        assert info["top_features"][0]["mean_abs_shap"] >= info["top_features"][-1]["mean_abs_shap"]
        assert len(info["ecological_checks"]) >= 2
        assert Path(info["importance_csv"]).exists()
        assert Path(info["shap_values_parquet"]).exists()

    # 不确定性区间
    intervals = pd.read_parquet(artifacts / "uncertainty_intervals.parquet")
    assert {"conformal", "bootstrap"} <= set(intervals["method"])
    assert (intervals["lower"] <= intervals["upper"]).all()
    unc_report = json.loads((artifacts / "uncertainty_report.json").read_text(encoding="utf-8"))
    assert unc_report["confidence"] == 0.9
    assert any("conformal" in g["methods"] for g in unc_report["groups"].values())

    # 图表与报告
    figures = list((outputs_root / "figures").glob("*.png"))
    assert len(figures) >= 7  # 3 目标模型预测图 + 区间图 + SHAP 图
    report_path = Path(env["artifacts"]["report"])
    assert report_path.exists()
    report_text = report_path.read_text(encoding="utf-8")
    for heading in ("数据与质量控制", "特征工程", "建模与交叉验证", "SHAP", "预测不确定性", "源汇估算", "工件与可追溯性"):
        assert heading in report_text
    assert "NEE" in report_text

    # 源汇估算：单位换算与判定
    budget = json.loads((artifacts / "carbon_budget.json").read_text(encoding="utf-8"))
    assert budget["sampling_seconds"] == 3600.0  # 合成数据为逐小时
    assert budget["classification"] in ("碳源", "碳汇", "中性", "无法判定")
    assert budget["n_days_valid"] > 0
    assert budget["total_net_gC_m2"] is not None


def test_pipeline_reports_error_for_missing_input(tmp_path):
    env = run_pipeline(tmp_path / "not_exists.csv", outputs_root=tmp_path / "out")
    assert env["status"] == "error"
    assert env["data"]["failed_step"] == "preprocessing"
    assert env["provenance"]["failed_step"] == "preprocessing"
