import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/summer-mdlm/scripts"))
from forward_information_flow import checkpoint


def test_pointer(tmp_path):
    (tmp_path / "model.safetensors").write_text("version https://git-lfs.github.com/spec/v1")
    with pytest.raises(SystemExit, match="Install the real"):
        checkpoint(tmp_path)


def test_trace(tmp_path):
    torch = pytest.importorskip("torch")
    from forward_trace_helpers import pair, forward, experiment, distance
    from forward_trace_plots import plots

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm2 = torch.nn.Identity()

        def forward(self, x):
            h = self.norm2(x + .2*x.mean(1, keepdim=True))
            return h + .1*h.tanh()

    class Toy(torch.nn.Module):
        mask_index = 0

        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(Block() for _ in range(12))
            self.embed = torch.nn.Embedding(16, 4)
            self.head = torch.nn.Linear(4, 16)

        def forward(self, ids, sigma):
            assert sigma is fixed and not self.training and not torch.is_grad_enabled()
            x = self.embed(ids)
            for block in self.blocks:
                x = block(x)
            return self.head(x)

    torch.manual_seed(7)
    m = Toy().eval()
    ids = torch.arange(1, 13)[None]
    fixed = torch.tensor([[.7]])
    valid = ids > 1
    a, b, j, targets = pair(ids, valid, 0, .5, 123)
    assert (a != b).sum() == 1 and targets.sum() == 5 and j != 0
    trace = {}
    args = m, m.blocks, b, fixed, targets
    torch.testing.assert_close(forward(*args, trace=trace), forward(*args))
    repeat = {}
    forward(*args, trace=repeat)
    for key, x in trace.items():
        assert x.shape == (12, 4)
        assert all((v == 0).all() for v in distance(x, repeat[key]))
    for i in range(12):
        x = trace[i,"block_input"]
        h = trace[i,"after_attention"]
        torch.testing.assert_close(h, x + .2*x.mean(0, keepdim=True))
        torch.testing.assert_close(trace[i,"after_mlp"], h + .1*h.tanh())
    with pytest.raises(RuntimeError):
        forward(*args, patch=(0,j,torch.ones(7)))
    rows, e = experiment(m, m.blocks, ids, valid, fixed, .5, 123, [0,5,11], 0, tmp_path)
    assert len(rows) == 432 and max(e["controls"].values()) == 0
    assert e["patches"][0]["output_kl"] > 0 and e["patches"][-1]["output_kl"] == 0
    assert all(not mod._forward_hooks and not mod._forward_pre_hooks for mod in m.modules())
    e["labels"] = ["toy"]*12
    plots(tmp_path, rows, [e])
    assert len(list(tmp_path.glob("*.png"))) == 3

    import json
    from forward_information_flow import SHA, write_csv
    sys.path.insert(0, str(ROOT / "scripts"))
    from export_forward_trace_to_site import export
    saved = torch.load(tmp_path / "masked_log_probs_0.pt", weights_only=True)
    assert saved["before"].shape == (5,16)
    e["before_words"] = ["toy"]*5
    for result in [e["reveal"], *e["patches"]]:
        result["words"] = ["toy"]*5
    fixture = dict(metadata=dict(sha256=SHA, teacher_forced_single_reveal=True,
                                 num_examples=1, sigma=.7), examples=[e], failed_controls=[])
    (tmp_path / "summary.json").write_text(json.dumps(fixture))
    write_csv(tmp_path / "trace_rows.csv", rows)
    view = export(tmp_path)["examples"][0]
    assert len(view["tokens"][j]["values"]) == 36
    write_csv(tmp_path / "trace_rows.csv", rows[:-12])
    with pytest.raises(ValueError, match="Incomplete"):
        export(tmp_path)


def test_variable_prefixes():
    torch = pytest.importorskip("torch")
    from forward_trace_helpers import prefix_order, pair
    lengths = [15, 31, 64, 1024]
    order = prefix_order(lengths, .5, 123)
    previous = None
    for n in lengths:
        ids = torch.arange(1,n+1)[None]
        before, after, j, targets = pair(ids, ids > 0, 0, .5, 123, order)
        assert j != 0 and targets.sum() == round(n*.5)-1
        if previous:
            for old, current in zip(previous, (before,after,targets)):
                assert torch.equal(old, current[:, :old.shape[1]])
        previous = before, after, targets
    with pytest.raises(ValueError):
        prefix_order([2,16], .5, 123)

