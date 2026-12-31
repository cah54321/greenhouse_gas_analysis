#!/usr/bin/env bash
# 启动温室气体源汇分析 MCP server（stdio），自动切换到项目根目录。
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
exec "$PROJECT_DIR/.venv_carbon_neutrality_ghg/bin/python" -m ghg_analysis.orchestration.mcp_server
