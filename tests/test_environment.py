"""环境冒烟测试：确认核心依赖与项目包可正常导入。"""

import importlib

import pytest

CORE_MODULES = [
    "numpy",
    "pandas",
    "scipy",
    "pyarrow",
    "sklearn",
    "xgboost",
    "shap",
    "matplotlib",
    "seaborn",
    "plotly",
    "streamlit",
]


@pytest.mark.parametrize("module", CORE_MODULES)
def test_core_dependency_importable(module):
    importlib.import_module(module)


def test_project_package_importable():
    import ghg_analysis

    assert ghg_analysis.__version__
