import numpy as np
import pytest
from mdlm_rethink.budget import refresh_topk, compare_at_matched_probe_counts


def test_exact_counts_and_ties():
    scores=np.array([.5,.5,.1,.8])
    assert refresh_topk(scores,.5).tolist()==[True,False,False,True]
    assert not refresh_topk(scores,0).any()
    assert refresh_topk(scores,1).all()
    with pytest.raises(ValueError): refresh_topk(scores,1.2)
    with pytest.raises(ValueError): refresh_topk([float('nan')],.5)


def test_matched_counts_reported_not_as_speedup():
    cases=[dict(label_flip=i%3==0, kl=float(i)/100) for i in range(10)]
    r=compare_at_matched_probe_counts(cases,{"a":np.arange(10),"b":np.arange(10)[::-1]},(.3,))
    assert r[0]["realized_refresh_fraction"]==r[1]["realized_refresh_fraction"]==.3
    assert all("FLOPs" in x["limitation"] for x in r)
