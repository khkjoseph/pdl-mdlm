import pytest
from mdlm_rethink.rollout_audit import audit_rollouts

def case(policy, cost, ppl, latency):
    return {"sequence_id":"s1","seed":2,"config_id":"fixed","policy":policy,
            "compute_units":cost,"gen_ppl":ppl,"latency_ms":latency}


def test_equal_realized_budget_vs_mismatch():
    rows=[case("dense",100,70,100),case("uniform",50,71,55),case("sensitivity",51,72,80)]
    r=audit_rollouts(rows,tolerance=.02)
    assert r["n_budget_matched"]==1
    assert r["uniform_vs_sensitivity"][0]["sensitivity_minus_uniform"]==1
    assert r["comparisons"][0]["speedup_measured"]==pytest.approx(100/55)
    rows[-1]["compute_units"]=40
    r=audit_rollouts(rows,tolerance=.02)
    assert r["n_not_budget_matched"]==1


def test_no_fake_baseline_or_duplicates():
    with pytest.raises(ValueError,match="missing dense"):
        audit_rollouts([case("uniform",50,70,60)])
    with pytest.raises(ValueError,match="duplicate"):
        audit_rollouts([case("dense",100,70,100)]*2)
