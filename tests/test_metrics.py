import numpy as np
from mdlm_rethink.metrics import compare_logits, kl_dense_to_stale, margin, entropy

def test_exact_equal_is_safe():
    a=[4,1,-2]
    r=compare_logits(a, a)
    assert r['label_flip']==0 and r['certified_same']
    assert r['kl'] == 0

def test_certification_sufficient_not_necessary():
    a=np.array([2.,1.,0.]); b=np.array([1.8,1.2,0.])
    assert compare_logits(a,b)['certified_same']
    assert compare_logits(a,b)['label_flip']==0
    c=np.array([0., 4., 0.])
    assert compare_logits(a,c)['label_flip']==1

def test_kl():
    assert kl_dense_to_stale([0,0],[0,0]) < 1e-12
    assert kl_dense_to_stale([2,0],[0,2]) > 0
    assert abs(margin([2,4,1])-2) < 1e-12
    assert entropy([0,0]) > entropy([3,0])
