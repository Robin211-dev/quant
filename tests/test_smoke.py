"""M0: Grundgerüst importierbar, Konfiguration gültig."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_package_imports():
    import quant
    import quant.backtest.engine
    import quant.validation.ledger
    import quant.validation.metrics
    import quant.validation.splitters

    assert quant.__doc__


def test_python_version_pinned():
    import sys

    assert sys.version_info[:2] == (3, 13)
    assert (ROOT / ".python-version").read_text().strip() == "3.13"


def test_configs_parse():
    uni = yaml.safe_load((ROOT / "config/universe.yaml").read_text())
    costs = yaml.safe_load((ROOT / "config/costs.yaml").read_text())
    settings = yaml.safe_load((ROOT / "config/settings.yaml").read_text())
    for group in uni["groups"].values():
        assert group["cost_profile"] in costs["profiles"]
        assert group["survivorship"] in {"none", "low", "high"}
        assert group["symbols"]
    assert settings["holdout_start"]
