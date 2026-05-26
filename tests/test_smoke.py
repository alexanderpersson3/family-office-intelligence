"""Smoke test — replace with real tests as the MVP lands."""
import importlib


def test_package_imports():
    mod = importlib.import_module("family_office_intel")
    assert mod.__version__
