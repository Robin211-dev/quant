import json

import pytest

from quant.rules import registry
from quant.rules.spec import RuleError, RuleSpec


def spec(**kw):
    base = {"name": "r-one", "criterion": "ret_1y", "top_n": 2, "rebalance_days": 21}
    return RuleSpec(**{**base, **kw})


def test_hash_stable_and_ignores_metadata():
    a, b = spec(description="x"), spec(description="y", name="other-name")
    assert a.spec_hash == b.spec_hash
    assert spec(top_n=3).spec_hash != a.spec_hash
    assert spec(groups=("xetra_etf", "us_etf")).spec_hash == spec().spec_hash


@pytest.mark.parametrize(
    "kw",
    [
        {"name": "A"},
        {"name": "x"},
        {"criterion": "foo"},
        {"top_n": 0},
        {"rebalance_days": 0},
        {"top_n": True},
        {"weighting": "foo"},
        {"symbols": ()},
    ],
)
def test_invalid_specs(kw):
    with pytest.raises(RuleError):
        spec(**kw)


def test_register_versioning_idempotent(tmp_path):
    p = tmp_path / "rules.jsonl"
    e1 = registry.register(spec(), p, "snap")
    e1b = registry.register(spec(description="neu"), p, "snap")
    assert e1b == e1 and e1["version"] == 1
    assert len(p.read_text().splitlines()) == 1
    e2 = registry.register(spec(top_n=3), p, "snap")
    assert e2["version"] == 2 and e2["spec_hash"] != e1["spec_hash"]
    assert registry.get("r-one", path=p)["version"] == 2
    assert registry.get("r-one", 1, path=p) == e1
    assert [r["version"] for r in registry.list_rules(p)] == [1, 2]
    # Datei nur angehängt: erste Zeile unverändert
    assert json.loads(p.read_text().splitlines()[0]) == e1
    with pytest.raises(RuleError):
        registry.get("nope", path=p)
    with pytest.raises(RuleError):
        registry.get("r-one", 9, path=p)
    assert registry.spec_of(e1).spec_hash == e1["spec_hash"]
