import json

import numpy as np
import pytest

from quant.validation.ledger import Ledger


def test_append_only_and_ids(tmp_path):
    led = Ledger(tmp_path / "ledger.jsonl")
    a = led.log("fam", "a", {"p": 1}, {"sr_period": 0.01, "n_obs": 100}, "snap")
    b = led.log("fam", "b", {"p": 2}, {"sr_period": -0.02, "n_obs": 100}, "snap")
    assert (a["id"], b["id"]) == ("EXP-0001", "EXP-0002")
    lines = (tmp_path / "ledger.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["name"] == "a"


def test_family_stats(tmp_path):
    led = Ledger(tmp_path / "ledger.jsonl")
    for i, sr in enumerate([0.01, 0.03, -0.01]):
        led.log("f1", f"v{i}", {}, {"sr_period": sr, "n_obs": 10}, "s")
    led.log("f2", "x", {}, {"sr_period": 0.5, "n_obs": 10}, "s")
    st = led.family_stats("f1")
    assert st["n_trials"] == 3
    assert st["sr_variance"] == pytest.approx(np.var([0.01, 0.03, -0.01], ddof=1))


def test_requires_dsr_inputs(tmp_path):
    led = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(ValueError):
        led.log("f", "x", {}, {"sharpe": 1.0}, "s")


def test_nan_metrics_serialised_as_null(tmp_path):
    led = Ledger(tmp_path / "ledger.jsonl")
    rec = led.log("f", "x", {}, {"sr_period": float("nan"), "n_obs": np.int64(3)}, "s")
    assert rec["metrics"]["sr_period"] is None
    assert led.family_stats("f") == {"n_trials": 1, "sr_variance": 0.0}


def test_identical_trial_not_counted_twice(tmp_path):
    led = Ledger(tmp_path / "ledger.jsonl")
    a = led.log("f", "x", {"w": 5}, {"sr_period": 0.1, "n_obs": 10}, "snap1")
    b = led.log("f", "x", {"w": 5}, {"sr_period": 0.1, "n_obs": 10}, "snap1")
    assert a["id"] == b["id"] and len(led.records()) == 1
    led.log("f", "x", {"w": 6}, {"sr_period": 0.1, "n_obs": 10}, "snap1")  # neue Variante
    led.log("f", "x", {"w": 5}, {"sr_period": 0.1, "n_obs": 10}, "snap2")  # neuer Datenstand
    assert len(led.records()) == 3


def test_family_stats_per_snapshot(tmp_path):
    led = Ledger(tmp_path / "ledger.jsonl")
    led.log("f", "x", {}, {"sr_period": 0.1, "n_obs": 10}, "old")
    led.log("f", "x", {}, {"sr_period": 0.2, "n_obs": 12}, "new")
    assert led.family_stats("f")["n_trials"] == 2
    assert led.family_stats("f", "new")["n_trials"] == 1
