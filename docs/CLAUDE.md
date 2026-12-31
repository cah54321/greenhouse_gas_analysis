---

# AI 赋能温室气体监测数据分析：项目方案总览

## 1. 项目目标

构建一个**以 LLM 为编排层、以确定性工具和机器学习模型为计算后端**的温室气体通量分析框架，完成：

0. 配置环境
1. 使用 **FLUXNET Shuttle** 获取站点尺度通量数据；
2. 使用 **Pandas/NumPy** 完成 QC 语义过滤与预处理；
3. 使用 **Scikit-learn / XGBoost / 可选 TensorFlow** 完成站点尺度 NEE/GPP/ER 建模；
4. 使用 **SHAP** 输出可解释的特征贡献；
5. 使用 **共形预测 / Bootstrap / 分位数回归** 输出不确定性区间；
6. 使用 **Matplotlib / Seaborn / Plotly + Streamlit/Dash** 展示结果；
7. 由 LLM Agent 通过工具调用协议调度上述模块，生成可追溯的源汇估算报告。

**核心边界**：LLM 不直接预测通量数值，不直接“从数据中生成特征”。数值由确定性工具返回，LLM 只负责选择工具、传参、读取结构化结果、解释和汇总。MVP 默认产出**站点尺度源汇估算**；区域/全球尺度需额外接入升尺度模块（UFLUX、FLUXCOM-X、WetCH4、GEE 等）。

---

## 2. 总体架构：两层设计

### 2.1 设计层

LLM 辅助生成/审查：
- 数据下载与筛选配置；
- 特征工程方案与代码；
- 模型配置、交叉验证方案；
- 报告模板与不确定性说明。

### 2.2 运行层

LLM Agent 作为**工作流协调器**，通过 MCP / LangChain tool calling 调用确定性工具。每个工具返回带 schema 的 JSON envelope，LLM 读取摘要和工件路径，不直接读取大规模原始数据。

```
用户问题
  ↓
Orchestrator Agent
  ├─ DataAgent       → FLUXNET Shuttle / 元数据清单
  ├─ QCAgent         → QC 报告 + 清洗后数据引用
  ├─ FeatureAgent    → 特征矩阵 + 特征字典
  ├─ ModelAgent      → 模型工件 + CV 指标 + 预测值
  ├─ ExplainAgent    → SHAP 摘要 + 生态学合理性检查
  ├─ UncertaintyAgent→ 预测区间 + 不确定性分解
  ├─ UpscaleAgent    → 可选：区域/全球升尺度产品
  └─ ReportAgent     → 源汇估算报告 + provenance
```

---

## 3. 项目结构

```
greenhouse_gas_analysis/
├── configs/
│   └── default.yaml              # 站点、QC 阈值、模型与不确定性配置示例
├── data/                         # 数据产物（内容不入库，仅保留 .gitkeep）
│   ├── raw/                      # FLUXNET Shuttle 原始下载数据
│   ├── interim/                  # 中间处理结果
│   └── processed/                # 清洗/特征化后可建模数据
├── docs/
│   └── CLAUDE.md                 # 项目方案总览
├── notebooks/                    # 探索性分析，按 01_xx.ipynb 顺序编号
├── outputs/                      # 运行产物（内容不入库，仅保留 .gitkeep）
│   ├── artifacts/                # 模型、特征矩阵、SHAP 值、JSON envelope 等
│   ├── figures/                  # 图表输出
│   └── reports/                  # 源汇估算报告
├── scripts/                      # 命令行入口（run_pipeline.py、run_multi_site.py）
├── src/
│   └── ghg_analysis/             # 安装包（见 pyproject.toml）
│       ├── data_collection/      # DataAgent：FLUXNET Shuttle / 元数据清单
│       ├── preprocessing/        # QCAgent：QC 语义过滤与预处理
│       ├── features/             # FeatureAgent：特征矩阵 + 特征字典
│       ├── modeling/             # ModelAgent：NEE/GPP/ER 建模与 CV
│       ├── explainability/       # ExplainAgent：SHAP + 生态学合理性检查
│       ├── uncertainty/          # UncertaintyAgent：共形/Bootstrap/分位数
│       ├── budget/               # 源汇估算：NEE 日积分（gC m-2）与碳源/碳汇判定
│       ├── visualization/        # Matplotlib 静态图 + streamlit_app.py 交互看板
│       ├── reporting/            # ReportAgent：报告生成 + provenance
│       ├── orchestration/        # pipeline.py 流水线、multi_site.py、tools.py 注册表、mcp_server.py
│       └── utils/                # 配置加载、日志、envelope、provenance
├── tests/                        # pytest 测试
├── .gitignore
├── .venv_carbon_neutrality_ghg/  # 项目虚拟环境（不入库）
├── pyproject.toml                # 包配置（src 布局）
├── requirements.txt              # 运行依赖
└── README.md
```

**扩展约定**：
- 每个子模块的 `__init__.py` 已注明对应 Agent 与职责边界，新增代码放在对应模块内，不跨层调用；
- 所有工具统一返回 JSON envelope（含 `status`、`summary`、`artifacts`、`provenance`），由 `utils/` 维护 schema；
- 大数据、模型与报告只写文件并传递路径，不进入 LLM 上下文；
- 可选升尺度模块（UFLUX/FLUXCOM-X/WetCH4/GEE）预留为独立子包，如 `src/ghg_analysis/upscaling/`，不影响站点尺度 MVP。

---

## 4. 实验进度（更新于 2026-12-24）

### 4.1 已完成

- [x] **环境配置**：虚拟环境 `.venv_carbon_neutrality_ghg/`（Python 3.10），依赖见 `requirements.txt`；无 GPU，使用 `xgboost-cpu`；官方 `fluxnet-shuttle` 从 GitHub 克隆至 `third_party/fluxnet-shuttle` 并以可编辑模式安装（不在 PyPI）。
- [x] **数据收集模块（DataAgent）**：实现目录快照发现/筛选、按站点下载、zip 校验与安全解压（防 zip-slip）、SHA256 与站点 JSON 清单、4 个 envelope 工具（`fluxnet.discover_catalog` / `query_catalog` / `download_sites` / `collect_sites`）。
  - 真实 Shuttle 目录发现已跑通：已生成快照并保存于 `data/raw/fluxnet_shuttle/catalog/`（ICOS 352 站点、TERN 52 站点、AmeriFlux 381 站点）。
  - **真实站点文件已下载并导入**：ICOS `CN-SnB`（上海北湖湿地，WET，2021 年，21.3MB，SHA256 `b4b957c9...75a792`）。
    - Shuttle 内部 aiohttp 流式下载实测仅约 40KB/s（多次超时）；同一链接用 curl 可达 0.8–1.9MB/s，26 秒下载完成。
    - 因此新增 `ingest_local_archives` / `fluxnet.ingest_archives` 工具：导入手动下载的 zip，仍走模块的 zip 校验、安全解压、SHA256 与 `manifests/CN-SnB.json` 清单流程；解压 18 个文件全部通过 CRC 校验。
  - 真实数据已跑通完整流水线：输出位于 `outputs/CN-SnB/`（21 张图 + `reports/report.md`）。**真实数据发现的问题与适配记录**：
    - `*_QC` 在真实 ONEFlux 文件中**同一文件混用两种编码**：主变量（TA_F、SW_IN_F、NEE_VUT_REF 等）为整数 flag（`0=实测，1=高质量插补，2=中等，3=差`），`NEE_VUT_MEAN_QC` 为 0–1 分数；已改为 `qc_scheme="auto"` **逐列自动识别**，flag 模式默认保留 `<=1`；增加真实语义测试。
    - `GPP/RECO` 无 `*_QC` 列；特征缺失改为建模折内中位数插补（避免丢弃约 40% 样本），插补中位数随模型工件保存供 SHAP 复用。
    - 单年数据不能按年分组 CV，已回退为**按时间顺序连续块 CV**（避免随机打乱泄漏）。
    - **CN-SnB 的 NT（夜间分割）产物异常**：`GPP_NT_VUT_REF` 与 SW_IN_F 相关仅 0.02，且存在 -50 µmol m⁻² s⁻¹ 等非物理值；DT 产物较合理（`GPP_DT_VUT_REF` 与 SW 相关 0.65，`RECO_DT_VUT_REF` 与 TA 相关 0.41）。真实实验建议用 `target_columns={"NEE":"NEE_VUT_REF","GPP":"GPP_DT_VUT_REF","ER":"RECO_DT_VUT_REF"}`。
    - 首次真实结果（DT 目标，单年 2021，时间分块 CV）：GPP xgboost OOF R²≈0.41（SHAP 合理性通过）；NEE OOF R²≈-0.39（存在极端夜间负值等异常，需增加物理范围/异常值过滤）；ER OOF R²≈-0.16；共形/ Bootstrap 区间在评估段覆盖率大体接近 90%；NEE 的 SW_IN_F 响应方向检查 1 项警告。说明仅靠 QC 等级过滤不足，仍需异常值/物理范围质控与多年数据验证。
- [x] **预处理（QCAgent）**：`-9999` 哨兵替换、时间戳解析、按 `*_QC` 阈值语义过滤（默认 0.8）、可选夜间过滤/短期插值、QC 报告输出（`cleaned_fluxnet.parquet`、`qc_report.json`）。
- [x] **特征工程（FeatureAgent）**：气象驱动特征自动选择、VPD 派生（缺 VPD 时由 TA/RH 计算）、时间周期 sin/cos 编码、特征字典输出。
- [x] **建模（ModelAgent）**：RandomForest / XGBoost、按年分块 GroupKFold 交叉验证、OOF 预测与 RMSE/MAE/R2/MBE 指标、joblib 模型工件。
- [x] **可解释性（ExplainAgent）**：SHAP 全局重要性与响应方向（Spearman）、生态学合理性检查；对 XGBoost 3.2 使用原生 `pred_contribs` 规避 shap 0.49 兼容问题。
- [x] **不确定性（UncertaintyAgent）**：分裂式共形预测、残差 Bootstrap、可选分位数回归；输出区间与覆盖率/区间宽度报告。
- [x] **可视化**：预测对比图、不确定性区间图、SHAP 重要性图（Matplotlib Agg 静态 PNG）。
- [x] **报告（ReportAgent）**：Markdown 报告（QC、特征、CV 指标表、SHAP 与生态学检查、覆盖率、工件与 provenance）。
- [x] **编排（Orchestrator）**：`run_pipeline` 串联 7 个步骤；`scripts/run_pipeline.py` 命令行入口；失败时返回含失败步骤的 error envelope。
- [x] **源汇估算模块（budget）**：NEE 通量按采样间隔积分（µmol CO2 m⁻² s⁻¹ → gC m⁻²，12.011 g/mol）、日覆盖度阈值（默认 0.75）、日/月汇总与碳源/碳汇判定（净通量<0 为碳汇），输出 `carbon_budget_daily.csv` 与 `carbon_budget.json`，已接入流水线第 6 步与报告第 6 节。
- [x] **物理/夜间异常质控**：`QCConfig` 支持 `value_ranges` 与 `night_lower_bounds`（如夜间 NEE < -5 视为非物理），真实多站点实验采用 `NEE ∈ [-80, 80]`、`GPP_DT ∈ [-5, 100]`、`RECO_DT ∈ [-5, 60]`、`NIGHT=1 时 NEE ≥ -5`。
- [x] **多站点真实数据与实验**：
  - 已下载并导入 4 个真实站点（均经 `ingest_local_archives` 校验解压）：ICOS `CN-SnB`（WET，2021，1 年）、`JP-Nuf`（DBF，2000–2001，2 年）、`CH-Crs`（GRA，2015–2016，2 年）、`KR-Nj2`（CRO，2023–2024，2 年）。
  - 新增 `orchestration/multi_site.py` 与 `scripts/run_multi_site.py`：自动检测 DT/NT 目标列、应用标准物理质控、批量运行并生成 `multi_site_summary.csv/json` 与 `multi_site_report.md`。
  - 真实结果（`outputs/experiment/`，每站点输出 9 个步骤 + 21 张图 + 报告）：
    - GPP（XGBoost）OOF R²：KR-Nj2 0.91、JP-Nuf 0.84、CH-Crs 0.66、CN-SnB 0.41；
    - NEE（XGBoost）OOF R²：JP-Nuf 0.78、KR-Nj2 0.77、CH-Crs 0.56、CN-SnB -0.52（该站点 NEE 质量仍异常）；
    - ER（XGBoost）OOF R²：KR-Nj2 0.49、CH-Crs 0.24、JP-Nuf -0.24、CN-SnB -0.16；
    - 共形区间评估覆盖率约 0.79–0.97（名义 0.90）；有效积分日占比 0.68–0.95；
    - 阶段源汇判定：CN-SnB 为碳源（+162.3 gC m⁻²，有效日仅 67.8%，需谨慎），CH-Crs、JP-Nuf、KR-Nj2 为碳汇（分别为 -15.1、-190.8、-12.6 gC m⁻²）。
- [x] **LLM 编排层**：`orchestration/tools.py` 提供 14 个工具的 JSON schema 注册表与 `dispatch_tool`；`orchestration/mcp_server.py` 基于 `mcp` 2.x `MCPServer` 暴露 14 个 MCP 工具（stdio 传输），所有工具返回统一 JSON envelope。
- [x] **Streamlit 交互看板**：`visualization/streamlit_app.py` 支持选择站点，展示指标、预测序列、源汇估算、SHAP、不确定性、图表与报告。
- [x] **测试**：`pytest` 共 31 项通过（环境、数据收集、预处理/质控、源汇积分、合成数据端到端流水线、工具注册表与 MCP server、看板辅助函数）。

### 4.2 未完成 / 待办

- [x] **真实数据下载与首轮适配验证**：已下载 `CN-SnB` 并完成解压、清单、真实流水线验证（见 4.1；QC 双编码、缺失插补、时间分块 CV 已修复）。
- [x] **物理/夜间异常质控**：已实现配置化 `value_ranges` / `night_lower_bounds` 并用于多站点实验（见 4.1）。
- [x] **多年份/多站点真实数据**：已下载并完成 4 站点实验（CN-SnB 1 年 + JP-Nuf/CH-Crs/KR-Nj2 各 2 年），采用 DT 目标列与物理质控。
- [x] **下载器速度问题**：已通过 `fluxnet.ingest_archives` 支持手动下载导入（curl 可达 3–4MB/s，Shuttle aiohttp 仍较慢）；如需可进一步增加自动 curl/requests 后端。
- [x] **源汇估算模块**：已完成日尺度积分、覆盖度阈值与碳源/碳汇判定，并接入流水线与报告。
- [x] **多站点实验与结果**：已完成 4 站点批量实验与汇总（`outputs/experiment/multi_site_report.md`）。
- [x] **LLM 编排层**：已实现 14 个工具的注册表与 MCP server（`python -m ghg_analysis.orchestration.mcp_server`）。
- [x] **Streamlit 交互看板**：已实现 `streamlit_app.py`。
- [ ] **真实数据结果复查与改进**：CN-SnB 的 NEE/ER 仍为负 R²，JP-Nuf ER 负 R²、CH-Crs ER R² 偏低；需进一步检查目标列/分割产物一致性（例如 DT 与 NEE 行级不一致）、更细致的异常质控、特征工程（滞后/季节交互/土壤水分缺失），或尝试更多基线模型（如 HistGradientBoosting、LightGBM）。
- [ ] **源汇估算改进**：当前仅对观测有效日积分、不做缺口插补；CN-SnB 有效日占比仅 67.8%，需评估 gap-filling 或基于模型填补，并考虑 NEE 不确定性区间传播到源汇总量（目前仅观测值点估计）。
- [ ] **实验设计定稿**：确定最终对比口径、验收指标与论文/课程报告中的研究问题表述；如需严格年际对比，可补充更多 2+ 年站点（ICOS 下载通道已恢复，单站点约 7–9 秒可下载完）。
- [ ] **实验报告定稿**：基于真实多站点结果撰写课程实验报告与结论（各站点单站报告已自动生成）。
- [ ] **可选**：升尺度模块（UFLUX/FLUXCOM-X/WetCH4/GEE）、TensorFlow 模型（若有需求再安装）、LangChain Agent 封装（当前可直接用 MCP 客户端驱动）。

### 4.3 关键路径/命令备忘

```bash
# 激活环境
source .venv_carbon_neutrality_ghg/bin/activate

# 目录快照（已生成，可复用 data/raw/fluxnet_shuttle/catalog/ 下文件）
python -c 'from ghg_analysis.data_collection import discover_catalog_tool; print(discover_catalog_tool(data_hubs=["icos"]))'

# 下载真实站点（CN-SnB 约 21MB，需较好网络）
python -c 'from ghg_analysis.data_collection import collect_sites_tool; print(collect_sites_tool(site_ids=["CN-SnB"], snapshot_file="data/raw/fluxnet_shuttle/catalog/fluxnet_shuttle_snapshot_20261224T163423.csv"))'

# 对解压后的 CSV 运行完整流水线
python scripts/run_pipeline.py <解压后的站点CSV路径> --outputs-root outputs

# 多站点实验（4 站点）
python scripts/run_multi_site.py data/raw/fluxnet_shuttle/sites/*/*FLUXMET_HH*.csv --outputs-root outputs/experiment

# MCP server（stdio）
python -m ghg_analysis.orchestration.mcp_server

# Streamlit 看板
streamlit run src/ghg_analysis/visualization/streamlit_app.py

# 运行测试
pytest -q
```

---