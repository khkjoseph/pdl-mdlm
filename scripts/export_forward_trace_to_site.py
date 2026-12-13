"""Export a small source-centered window only from completed controlled runs."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/summer-mdlm/scripts"))
from forward_information_flow import SHA


def export(folder):
    data = json.loads((folder / "summary.json").read_text())
    meta = data["metadata"]
    examples = data["examples"]
    if (data["failed_controls"] or meta["sha256"] != SHA or not meta["teacher_forced_single_reveal"]
            or not examples or len(examples) != meta["num_examples"]):
        raise ValueError("Expected a completed MDLM run")
    views = []
    for e in examples:
        if any(not 0 <= e["controls"][name] <= 1e-5 for name in ("final","unhooked","repeat","noop")):
            raise ValueError("Failed control")
        j = e["source_position"]
        start = 0 if "lengths" in meta and j < 16 else max(0,j-8)
        indices = sorted(set(range(start, min(len(e["groups"]),j+9))) |
                         {min(e["positions"], key=lambda k: abs(k-j))})
        tokens = {}
        for k in indices:
            t = tokens[k] = dict(label=e["labels"][k], group=e["groups"][k], values=[None]*36)
            if k in e["positions"]:
                i = e["positions"].index(k)
                t.update(before=e["before_words"][i], after=e["reveal"]["words"][i],
                         kl=e["reveal"]["per_token_kl"][i],
                         patches=[dict(layer=p["layer"], word=p["words"][i],
                                       kl=p["per_token_kl"][i]) for p in e["patches"]])
        views.append(dict(tokens=tokens, source=j, count=len(e["positions"]),
                          changes=e["reveal"]["top1_disagreement"]))
    with (folder / "trace_rows.csv").open() as f:
        for r in csv.DictReader(f):
            t = views[int(r["example_id"])]["tokens"].get(int(r["token_position"]))
            if t:
                index = 3*int(r["layer"]) + ("block_input","after_attention","after_mlp").index(r["point"])
                value = float(r["delta_l2"])
                if not math.isfinite(value) or value < 0 or t["values"][index] is not None:
                    raise ValueError("Invalid or duplicate trace")
                t["values"][index] = float(f"{value:.6g}")
    if any(None in t["values"] for v in views for t in v["tokens"].values()):
        raise ValueError("Incomplete trace")
    return dict(examples=views, sha256=SHA, sigma=meta["sigma"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    result = export(parser.parse_args().folder)
    (ROOT / "site/data/forward_information_flow.json").write_text(
        json.dumps(result, allow_nan=False, separators=(",",":")))

