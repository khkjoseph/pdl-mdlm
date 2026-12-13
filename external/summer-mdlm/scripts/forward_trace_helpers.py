"""Observations at residual boundaries of the archived HF DDiTBlock."""
from contextlib import ExitStack
import torch

POINTS = ("block_input", "after_attention", "after_mlp")


def prefix_order(lengths, fraction, seed):
    """Select additional masks only in the newly appended suffix."""
    rng = torch.Generator().manual_seed(seed)
    order = []
    start = 0
    for end in lengths:
        count = round(end*fraction) - len(order)
        if end <= start or count < 0 or count > end-start or round(end*fraction) < 2:
            raise ValueError("Use increasing lengths with at least two initial masks")
        candidates = torch.randperm(end-start, generator=rng) + start
        if not start and candidates[0] == 0:
            candidates = candidates.roll(-1)  # don't reveal BOS
        order.extend(candidates[:count].tolist())
        start = end
    return torch.tensor(order)


def pair(ids, valid, mask, fraction, seed, order=None):
    eligible = valid[0].nonzero().flatten().cpu()
    n = round(len(eligible) * fraction)
    if n < 2 or (ids[valid] == mask).any():
        raise ValueError("Need clean IDs and at least two masked valid positions")
    if order is None:
        order = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(seed))
    selected = eligible[order[:n]]
    j = int(selected[0])
    before = ids.clone()
    before[0, selected] = mask
    after = before.clone()
    after[0, j] = ids[0, j]
    targets = valid & (after == mask)
    if (before != after).sum() != 1 or targets.sum() != n - 1:
        raise ValueError("Invalid reveal")
    return before, after, j, targets


def distance(a, b):
    na, nb = a.norm(dim=-1), b.norm(dim=-1)
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    d = torch.where((na == 0) | (nb == 0), (na != nb).float(), 1 - cos.clamp(-1, 1))
    return (a-b).norm(dim=-1), torch.where((a == b).all(-1), 0., d)


def compare(a, b):
    kl = (a.exp() * (a-b)).sum(-1)
    if not kl.isfinite().all() or kl.min() < -2e-6:
        raise ArithmeticError(f"Invalid KL, minimum {kl.min()}")
    changed = a.argmax(-1) != b.argmax(-1)
    return dict(n_masked_eval=len(a), output_kl=kl.clamp_min(0).mean().item(),
                top1_disagreement=int(changed.sum()),
                per_token_kl=kl.clamp_min(0).tolist(), top1=b.argmax(-1).tolist())


@torch.inference_mode()
def forward(model, blocks, ids, sigma, targets, trace=None, patch=None):
    if model.training:
        raise ValueError("Call eval() before tracing")
    with ExitStack() as stack:
        if trace is not None:
            def record(layer, point, x):
                if x.ndim != 3 or x.shape[:2] != ids.shape:
                    raise ValueError("Unexpected residual shape")
                trace[layer, point] = x[0].to('cpu', torch.float32, copy=True)

            for i, block in enumerate(blocks):
                stack.callback(block.register_forward_pre_hook(
                    lambda m, args, i=i: record(i, POINTS[0], args[0])).remove)
                stack.callback(block.norm2.register_forward_pre_hook(
                    lambda m, args, i=i: record(i, POINTS[1], args[0])).remove)
                stack.callback(block.register_forward_hook(
                    lambda m, args, out, i=i: record(i, POINTS[2], out)).remove)
        if patch is not None:
            layer, j, value = patch

            def replace(module, args, out):
                result = out.clone()
                result[0, j] = value.to(out)
                return result

            stack.callback(blocks[layer].register_forward_hook(replace).remove)
        return model(ids, sigma)[targets].float().log_softmax(-1).cpu()


def experiment(model, blocks, ids, valid, sigma, fraction, seed, layers, example, output_dir=None, order=None):
    before, after, j, targets = pair(ids, valid, model.mask_index, fraction, seed, order)
    old, new = {}, {}

    def run(x, **kwargs):
        return forward(model, blocks, x, sigma, targets, **kwargs)

    a = run(before, trace=old)
    b = run(after, trace=new)
    checks = {}

    def control(name, result):
        checks[name] = (result-b).abs().max().item()
        torch.testing.assert_close(result, b, atol=1e-5, rtol=0)

    control("unhooked", run(after))
    repeat = {}
    control("repeat", run(after, trace=repeat))
    for key in new:
        torch.testing.assert_close(new[key], repeat[key], atol=1e-5, rtol=0)
    del repeat
    control("noop", run(after, patch=(layers[0], j, new[layers[0], POINTS[2]][j])))
    base = dict(example_id=example, seed=seed, source_position=j)
    patches = []
    for layer in layers:
        result = run(after, patch=(layer, j, old[layer, POINTS[2]][j]))
        if layer == len(blocks)-1:
            control("final", result)
        patches.append(dict(**base, layer=layer, **compare(b, result)))
    if output_dir is not None:
        torch.save(dict(before=a, after=b, positions=targets[0].nonzero().flatten().cpu()),
                   output_dir / f"masked_log_probs_{example}.pt")
    positions = targets[0].nonzero().flatten().tolist()
    groups = ["source" if k == j else "masked" if k in positions else
              "visible" if ok else "padding" for k, ok in enumerate(valid[0].tolist())]
    rows = []
    source_id = int(ids[0, j])
    for layer, point in old:
        l2, cosine = distance(old[layer, point], new[layer, point])
        for k, group in enumerate(groups):
            rows.append(dict(**base, stage="fixed_sigma", sigma=sigma.item(),
                             source_token_id=source_id, layer=layer, point=point,
                             token_position=k, token_group=group,
                             delta_l2=l2[k].item(), cosine_distance=cosine[k].item()))
    return rows, dict(**base, source_token_id=source_id, groups=groups,
                      positions=positions, before_top1=a.argmax(-1).tolist(),
                      reveal=compare(a, b), patches=patches, controls=checks)

