# LLM 全链路测试提示词：全新站点 IT-Bsn

本文件记录一次“从数据收集到温室气体源汇估算与自然语言解释”的 LLM（Claude Code + MCP）测试提示词。

## 测试对象

- 站点：**IT-Bsn（Bussoleno，意大利草地）**
- 数据源：ICOS
- IGBP：GRA
- 年份：2020–2021（2 年）
- 产品：`EUF_IT-Bsn_FLUXNET_2020-2021_v1.3_r1.zip`
- 本地此前**没有**该站点数据（当前 `data/raw/fluxnet_shuttle/sites/` 仅存 CH-Crs、CN-SnB、JP-Nuf、KR-Nj2），因此本测试覆盖完整的数据收集→分析→解释流程。
- 输出目录：`outputs/llm_test/IT-Bsn`
- 预期解压后的主数据文件：`data/raw/fluxnet_shuttle/sites/IT-Bsn/EUF_IT-Bsn_FLUXNET_FLUXMET_HH_2020-2021_v1.3_r1.csv`
  （以工具返回的实际路径为准）

## 前置条件

1. 已按 `README.md` 注册并连接 MCP server `ghg-carbon-neutrality`（使用 `scripts/mcp_server.sh`），Claude Code 中 `/mcp` 显示 connected 且可见 14 个工具。
2. 当前目录为项目根目录 `/home/cah/llm/other/greenhouse_gas_analysis`。
3. 目录快照存在：`data/raw/fluxnet_shuttle/catalog/fluxnet_shuttle_snapshot_20261224T163423.csv`；若无则由 LLM 调用 `fluxnet_discover_catalog` 重新生成。

## 提示词（复制给 Claude Code）

```text
请使用 ghg-carbon-neutrality MCP server 的工具，完成一次“对全新站点从数据收集到温室气体源汇估算与自然语言解释”的完整测试。目标站点：IT-Bsn（Bussoleno，意大利草地，ICOS）。所有数值必须来自工具返回结果或生成的文件，禁止自行估算或编造。

请严格按以下步骤执行，并展示关键工具调用参数与返回摘要：

1. 目录查询与站点确认
- 使用目录快照 data/raw/fluxnet_shuttle/catalog/fluxnet_shuttle_snapshot_20261224T163423.csv，调用 fluxnet_query_catalog 查询 site_ids=["IT-Bsn"]；若快照不存在，先调用 fluxnet_discover_catalog(data_hubs=["icos"]) 生成快照再查询。
- 汇报站点名称、data_hub、IGBP、年份范围、fluxnet_product_name 与 download_link，并确认该站点在 data/raw/fluxnet_shuttle/sites/ 下此前没有数据。

2. 全新站点数据收集、校验与解压
- 该站点本地尚无数据，需要先完成数据收集。优先方案：如果当前客户端具备 shell 权限，请从第 1 步查询得到的 download_link 用 curl 下载 zip（ICOS 链接需用 cookie jar 跟随跳转，例如 curl -sS -L -c /tmp/itbsn.cookie -b /tmp/itbsn.cookie "<download_link>" -o data/raw/fluxnet_shuttle/archives/EUF_IT-Bsn_FLUXNET_2020-2021_v1.3_r1.zip），下载完成后调用 fluxnet_ingest_archives(archive_paths=["data/raw/fluxnet_shuttle/archives/EUF_IT-Bsn_FLUXNET_2020-2021_v1.3_r1.zip"], snapshot_file="data/raw/fluxnet_shuttle/catalog/fluxnet_shuttle_snapshot_20261224T163423.csv") 完成 zip 校验、安全解压、SHA256 计算与清单生成。
- 备选方案：如果无法使用 shell，则调用 fluxnet_collect_sites(site_ids=["IT-Bsn"], snapshot_file="data/raw/fluxnet_shuttle/catalog/fluxnet_shuttle_snapshot_20261224T163423.csv") 下载并解压；若下载较慢请如实汇报进度，不要伪造完成。
- 汇报最终使用的 FLUXMET_HH CSV 路径、压缩包 SHA256、清单路径与解压文件数量；确认解压成功后再进入下一步。

3. 运行分析流水线
调用 pipeline_run，参数如下：
- input_csv：第 2 步得到的 IT-Bsn FLUXMET_HH CSV 完整路径（预计为 data/raw/fluxnet_shuttle/sites/IT-Bsn/EUF_IT-Bsn_FLUXNET_FLUXMET_HH_2020-2021_v1.3_r1.csv，以实际为准）
- outputs_root："outputs/llm_test/IT-Bsn"
- qc_config：
  {
    "qc_scheme": "auto",
    "max_qc_flag": 1,
    "target_columns": {"NEE": "NEE_VUT_REF", "GPP": "GPP_DT_VUT_REF", "ER": "RECO_DT_VUT_REF"},
    "value_ranges": {"NEE_VUT_REF": [-80, 80], "GPP_DT_VUT_REF": [-5, 100], "RECO_DT_VUT_REF": [-5, 60]},
    "night_lower_bounds": {"NEE_VUT_REF": -5.0}
  }
- feature_config：
  {"target_columns": {"NEE": "NEE_VUT_REF", "GPP": "GPP_DT_VUT_REF", "ER": "RECO_DT_VUT_REF"}}
- model_settings：
  {
    "target_columns": {"NEE": "NEE_VUT_REF", "GPP": "GPP_DT_VUT_REF", "ER": "RECO_DT_VUT_REF"},
    "models": ["random_forest", "xgboost"],
    "cv_folds": 2,
    "rf_n_estimators": 40,
    "xgb_n_estimators": 80
  }
- shap_max_samples：300
- confidence：0.9
注意：MCP 工具中模型配置参数名是 model_settings。

确认返回 status 为 "ok"，并列出生成的工件路径（report、predictions、shap_summary、carbon_budget 等）。

4. 读取工件并生成自然语言分析报告
请读取以下文件（若文件不存在需说明）：
- outputs/llm_test/IT-Bsn/reports/report.md
- outputs/llm_test/IT-Bsn/artifacts/qc_report.json
- outputs/llm_test/IT-Bsn/artifacts/model_metrics.json
- outputs/llm_test/IT-Bsn/artifacts/shap_summary.json
- outputs/llm_test/IT-Bsn/artifacts/uncertainty_report.json
- outputs/llm_test/IT-Bsn/artifacts/carbon_budget.json
- outputs/llm_test/IT-Bsn/artifacts/pipeline_manifest.json

然后输出一份中文自然语言报告，包含：
(1) 数据收集与质控概况：站点信息、zip 校验/SHA256、输入与 QC 后行数、QC 方案与物理/夜间过滤效果；
(2) 模型表现：NEE/GPP/ER 各自最佳模型、OOF RMSE/R²、交叉验证策略（该站点为 2020–2021 两年，应按年分块 CV）及局限性；
(3) 可解释性：各目标前 3–5 个 SHAP 主要贡献特征、响应方向与生态学合理性检查结果（哪些通过、哪些警告）；
(4) 不确定性：名义置信度、共形/Bootstrap 评估覆盖率与平均区间宽度；
(5) 源汇估算：日积分单位说明（µmol CO₂ m⁻² s⁻¹ → gC m⁻²）、有效积分日数与占比、总净通量、月份分布、碳源/碳汇判定；
(6) 谨慎结论与边界：明确说明这是通量塔足迹（站点尺度）的粗略估算，不是大区域或行政区尺度的完整源汇清单；若有效积分日占比不足或模型 R² 较低，请指出结论的可靠性限制；
(7) 可追溯性：列出使用过的工具、关键参数、SHA256 与报告/工件路径。

5. 最后用 3 句话给出适合课程汇报的总结：IT-Bsn 在 2020–2021 年初步表现为碳源还是碳汇、主要驱动因子是什么、本结论的适用范围和主要不确定性来源。
```

## 预期验收标准

- LLM 会真实调用 MCP 工具，对话中可见工具名与参数（查询 → 收集/导入 → `pipeline_run` → 读取工件）；
- `fluxnet_ingest_archives` 或 `fluxnet_collect_sites` 返回 `status="ok"`，`data/raw/fluxnet_shuttle/manifests/IT-Bsn.json` 生成，`sites/IT-Bsn/` 下有解压后的 18 个文件；
- `pipeline_run` 返回 `status="ok"`，生成 `outputs/llm_test/IT-Bsn/artifacts/`、`figures/`、`reports/report.md`；
- LLM 报告中的数值与 `model_metrics.json`、`shap_summary.json`、`uncertainty_report.json`、`carbon_budget.json` 一致；
- 报告明确说明站点足迹尺度的局限与大区域升尺度未纳入。
