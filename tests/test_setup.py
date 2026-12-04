"""Setup check only: confirms the environment can load the core libraries."""

import importlib

import pytest


@pytest.mark.parametrize("name", ["lightgbm", "numpy", "pandas", "pyarrow", "sklearn", "ml"])
def test_import(name):
    importlib.import_module(name)
