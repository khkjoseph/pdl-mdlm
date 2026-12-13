import pytest

def test_hidden_state_replacement_if_torch_available():
    torch=pytest.importorskip('torch')
    from mdlm_rethink.torch_hooks import replace_token_states
    block=torch.nn.Identity()
    z=torch.ones(1,3,2)
    cache=torch.zeros_like(z)
    with replace_token_states(block,cache,[1]):
        out=block(z)
        assert torch.equal(out[0,1],torch.zeros(2))
        assert torch.equal(out[0,0],torch.ones(2))
    assert torch.equal(block(z),z)
