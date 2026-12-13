"""Compare identical masked targets as the right context grows."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from export_forward_trace_to_site import export, ROOT
from forward_information_flow import write_csv


def compare(folder):
    lengths = sorted(int(p.name) for p in folder.iterdir() if p.is_dir() and p.name.isdigit())
    views, rows = [], []
    for length in lengths:
        path = folder / str(length)
        view = export(path)
        data = json.loads((path / "summary.json").read_text())
        meta = data["metadata"]
        examples = data["examples"]
        if length == lengths[0]:
            base = examples
            baseline = meta
        if (lengths != meta["lengths"] or meta["length"] != length or len(examples) != len(base)
                or any(meta[k] != baseline[k] for k in ("seed","sigma","mask_fraction","sha256","split"))):
            raise ValueError("Inconsistent sweep metadata")
        pooled, differences = [], []
        for first, e, v in zip(base, examples, view["examples"]):
            positions = first["positions"]
            n = len(positions)
            if (first["source_position"] != e["source_position"] or positions != e["positions"][:n]
                    or e["input_ids"][:lengths[0]] != first["input_ids"]
                    or len(e["input_ids"]) != length or e["groups"][:lengths[0]] != first["groups"]):
                raise ValueError("Changed shared tokens or masks")
            kl = e["reveal"]["per_token_kl"][:n]
            flips = [a != b for a,b in zip(e["before_top1"][:n],e["reveal"]["top1"][:n])]
            pooled.extend(kl)
            differences.extend(flips)
            v.update(length=length, shared=n, sharedChanges=sum(flips), sharedKL=mean(kl))
            views.append(v)
        rows.append(dict(tokens=length, shared_targets=len(pooled), shared_top1_changes=sum(differences),
                         shared_mean_kl=mean(pooled), **data["reveal"]))
    write_csv(folder / "length_comparison.csv", rows)
    fig, axes = plt.subplots(2, figsize=(10,7), sharex=True, layout="constrained")
    fig.suptitle(f"MDLM-OWT  /  One reveal, growing right context\n{len(base)} validation passages · same {len(pooled)} masked targets across lengths", fontsize=15)
    for ax, key, label, color in zip(axes, ["shared_mean_kl","shared_top1_changes"],
                                      ["Mean KL (nats)", "Changed top guesses"], ["#086b68","#b64d25"]):
        vals = [r[key] for r in rows]
        ax.plot(range(len(rows)), vals, marker="o", linewidth=2.5, color=color)
        ax.set_ylim(0, max(vals)*1.3 or 1)
        for i,y in enumerate(vals):
            ax.annotate(f"{y:.3g}", (i,y), xytext=(0,9), textcoords="offset points", ha="center")
        ax.set_ylabel(label)
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[1].set_xticks(range(len(rows)), lengths)
    axes[1].set_xlabel("Input length in GPT-2 tokens · before vs after reveal at each length")
    fig.savefig(folder / "length_comparison.png", dpi=160)
    plt.close(fig)
    result = dict(examples=views, sha256=meta["sha256"], sigma=meta["sigma"], lengths=lengths)
    (ROOT / "site/data/forward_information_flow.json").write_text(json.dumps(result,allow_nan=False,separators=(",",":")))


if __name__ == "__main__":
    compare(Path(sys.argv[1]))

