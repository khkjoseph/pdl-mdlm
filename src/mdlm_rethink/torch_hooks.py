"""Optional controlled hidden-state intervention for existing PyTorch MDLM backbone.

This does NOT implement accelerated KV caching. It tests effect of a stale hidden state
under the same input/context. Requires manual selection of a real backbone block.
"""
from contextlib import contextmanager


@contextmanager
def replace_token_states(block, cached, token_positions):
    """Temporarily replace [B,L,D] block outputs at selected token positions.

    Supports tensor or tuple whose first member is a tensor. Clone avoids in-place
    modification. For use under torch.no_grad(), with identical input and time.
    """
    import torch
    def hook(_module, _inputs, output):
        state = output[0] if isinstance(output, tuple) else output
        if state.ndim != 3 or tuple(state.shape) != tuple(cached.shape):
            raise ValueError("Expected matching [batch, length, width] hidden states")
        changed = state.clone()
        changed[:, token_positions, :] = cached[:, token_positions, :].to(changed.device)
        if isinstance(output, tuple):
            return (changed, *output[1:])
        return changed
    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
