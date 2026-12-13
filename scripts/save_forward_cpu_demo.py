"""Persist a synthetic trace separately from the trained MDLM output."""
import json
from pathlib import Path
import sys
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/summer-mdlm/scripts"))
from forward_information_flow import write_csv
from forward_trace_helpers import experiment
from forward_trace_plots import plots


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(32)
        self.attn = nn.MultiheadAttention(32, 4, batch_first=True)
        self.norm2 = nn.LayerNorm(32)
        self.mlp = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, x):
        h = self.norm1(x)
        x = x + .5 * self.attn(h, h, h, need_weights=False)[0]
        return x + .5 * self.mlp(self.norm2(x))


class Toy(nn.Module):
    mask_index = 0

    def __init__(self, n):
        super().__init__()
        self.embedding = nn.Embedding(n+1, 32)
        self.position = nn.Embedding(n, 32)
        self.blocks = nn.ModuleList(Block() for _ in range(12))
        self.head = nn.Linear(32, n+1)

    def forward(self, ids, sigma):
        x = self.embedding(ids) + self.position(torch.arange(ids.size(1)))
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def main():
    out = ROOT / "results/forward_information_flow/synthetic_cpu_demo"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(7)
    words = "The little fox crossed a narrow river and disappeared into tall grass".split()
    model = Toy(len(words)).eval()
    ids = torch.arange(1, len(words)+1)[None]
    rows, e = experiment(model, model.blocks, ids, ids > 0, torch.tensor([[.7]]),
                         .5, 123, [0,5,11], 0, out)
    e["synthetic"] = True
    e["labels"] = ["[MASK]" if g == "masked" else w for w,g in zip(words, e["groups"])]
    j = e["source_position"]
    e["labels"][j] = "[MASK] → " + words[j]
    for r in rows:
        r.update(stage="synthetic_cpu_demo", label=e["labels"][r["token_position"]])
    write_csv(out / "trace_rows.csv", rows)
    write_csv(out / "patch_rows.csv", [dict(stage="synthetic_cpu_demo",
              **{k:v for k,v in p.items() if not isinstance(v,list)}) for p in e["patches"]])
    metadata = dict(synthetic=True, checkpoint=None, model="Untrained CPU Transformer, 12 blocks, 4 heads, width 32",
                    torch=torch.__version__, model_seed=7, mask_seed=123, sigma_ignored=True,
                    vocabulary=["[MASK]"]+words, input_ids=ids[0].tolist())
    for name,data in [("metadata",metadata),("summary",e)]:
        (out / (name+".json")).write_text(json.dumps(data, indent=2, allow_nan=False))
    plots(out, rows, [e])
    print(e["labels"], e["controls"], len(rows), [p["output_kl"] for p in e["patches"]])


if __name__ == "__main__":
    main()
