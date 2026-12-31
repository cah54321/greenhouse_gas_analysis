# AI 赋能碳中和温室气体源汇分析

该项目旨在提供一系列工具给大语言模型（LLM），使其能够处理原始通量数据并生成人类可读的源汇估算结果。项目方案总览见 [`docs/CLAUDE.md`](docs/CLAUDE.md)。

## 目录结构
```
greenhouse_gas_analysis/
├── configs/default.yaml          # 默认配置示例
├── data/                         # 数据（不入库）
│   ├── raw/                      # 原始数据
│   ├── interim/                  # 中间结果
│   └── processed/                # 处理后数据
├── docs/                         # 项目文档
├── notebooks/                    # Jupyter 笔记本
├── outputs/                      # 运行产物（不入库）
│   ├── artifacts/                # 模型、特征矩阵、SHAP 值等
│   ├── figures/                  # 图表
│   └── reports/                  # 源汇估算报告
├── scripts/                      # 命令行入口与批处理脚本
├── src/ghg_analysis/             # 源代码包
│   ├── data_collection/          # DataAgent：FLUXNET Shuttle / 元数据
│   ├── preprocessing/            # QCAgent：QC 语义过滤与预处理
│   ├── features/                 # FeatureAgent：特征矩阵与特征字典
│   ├── modeling/                 # ModelAgent：NEE/GPP/ER 建模
│   ├── explainability/           # ExplainAgent：SHAP 与合理性检查
│   ├── uncertainty/              # UncertaintyAgent：不确定性区间
│   ├── visualization/            # 可视化与 Streamlit 展示
│   ├── reporting/                # ReportAgent：报告与 provenance
│   ├── orchestration/            # Orchestrator 与工具调用协议
│   └── utils/                    # 通用工具
├── tests/                        # 测试
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 环境配置

项目自带课程项目虚拟环境 `.venv_carbon_neutrality_ghg/`（Python 3.10，使用 `uv` 创建），对应依赖见 `requirements.txt`，包以可编辑模式安装（`import ghg_analysis`）。

```bash
# 激活环境（每次新开终端）
source .venv_carbon_neutrality_ghg/bin/activate

# 冒烟测试
python -c "import ghg_analysis, sklearn, xgboost, shap, streamlit; print('OK')"
pytest

# 如需从头重建环境（国内网络可指定镜像）
uv venv .venv_carbon_neutrality_ghg --python python3.10 --seed
uv pip install --python .venv_carbon_neutrality_ghg/bin/python \
    --index-url https://mirrors.aliyun.com/pypi/simple/ \
    -r requirements.txt -e .
```

`fluxnet-shuttle` 未发布到 PyPI，需克隆官方仓库后以可编辑模式安装（当前已安装）：

```bash
git clone --depth 1 https://github.com/fluxnet/shuttle.git third_party/fluxnet-shuttle
uv pip install --python .venv_carbon_neutrality_ghg/bin/python --no-deps -e third_party/fluxnet-shuttle
```

说明：
- 本机无 GPU，`xgboost` 采用 `xgboost-cpu`，避免拉取 CUDA 依赖。
- TensorFlow 为可选依赖，当前未安装，需要时执行 `.venv_carbon_neutrality_ghg/bin/pip install tensorflow`。
- Jupyter 使用该环境时，可在激活后执行 `python -m ipykernel install --user --name carbon-neutrality-ghg --display-name "Python (碳中和温室气体源汇)"`。

## 数据收集模块用法

数据默认落在 `data/raw/fluxnet_shuttle/`，布局为 `catalog/`（目录快照）、`archives/`（原始 zip）、`sites/<站点>/`（安全解压结果）、`manifests/<站点>.json`（sha256、文件列表、来源元数据与 provenance）。

```python
from ghg_analysis.data_collection import (
    collect_sites_tool, discover_catalog_tool, query_catalog_tool,
)

# 1) 生成目录快照（查询 AmeriFlux / ICOS / TERN）
env = discover_catalog_tool(data_hubs=["ameriflux", "icos", "tern"])
print(env["summary"], env["artifacts"]["snapshot_file"])

# 2) 查询目录（仅返回精简记录，适合 LLM 读取）
snapshot = env["artifacts"]["snapshot_file"]
print(query_catalog_tool(snapshot, igbp=["DBF"], start_year=2015, limit=10))

# 3) 一站式下载并解压指定站点（必须显式给出 site_ids）
env = collect_sites_tool(
    site_ids=["US-Ha1"],
    snapshot_file=snapshot,
    user_info={"ameriflux": {"intended_use": 5,
                             "description": "碳中和温室气体源汇课程项目"}},
)
print(env["summary"], env["artifacts"]["extracted_dirs"])
```

所有工具均返回统一 JSON envelope：`status`、`summary`、`artifacts`、`data`、`provenance`。

## 分析流水线用法

一次调用完成 QC → 特征 → 建模 → SHAP → 不确定性 → 可视化 → 报告：

```python
from ghg_analysis.orchestration import run_pipeline

env = run_pipeline(
    "data/raw/fluxnet_shuttle/sites/CN-SnB/xxx.csv",  # FLUXNET 原始/解压 CSV
    outputs_root="outputs",
    qc_config={"qc_threshold": 0.8},
    model_config={"models": ["random_forest", "xgboost"], "cv_folds": 5},
    shap_max_samples=1000,
    confidence=0.9,
    uncertainty_methods=("conformal", "bootstrap"),
)
print(env["summary"], env["artifacts"]["report"])
```

命令行方式：

```bash
python scripts/run_pipeline.py path/to/FLUXNET_HH.csv --outputs-root outputs
```

多站点批量实验（自动识别 DT/NT 目标列并汇总对比）：

```bash
python scripts/run_multi_site.py \
  data/raw/fluxnet_shuttle/sites/*/*FLUXMET_HH*.csv \
  --outputs-root outputs/experiment
```

源汇估算模块（NEE 积分到 gC m⁻² 并判定碳源/碳汇）已集成到流水线第 6 步，输出 `carbon_budget_daily.csv` 与 `carbon_budget.json`。

LLM 编排层（MCP server，stdio）：

```bash
python -m ghg_analysis.orchestration.mcp_server
# 或在 MCP 客户端中配置 command 为虚拟环境 python、args 为本模块
```

Streamlit 看板：

```bash
streamlit run src/ghg_analysis/visualization/streamlit_app.py
```

输出结构：

```
outputs/
├── artifacts/   # 清洗数据、特征、模型、预测、SHAP、不确定性区间、清单 JSON
├── figures/     # 预测对比图、不确定性区间图、SHAP 重要性图
└── reports/     # report.md（含指标表、生态学检查、覆盖率与 provenance）
```

各模块也可单独以工具函数调用（均返回统一 JSON envelope）：`preprocess_fluxnet_tool`、`build_features_tool`、`train_models_tool`、`explain_models_tool`、`uncertainty_intervals_tool`、`generate_figures_tool`、`generate_report_tool`。

## 使用方法
请参考各模块的文档说明和示例代码。
