"""Audit entire-generation results from a separately run MDLM sampler.

Input is intentionally independent of per-token diagnostic probes. The analysis
never infers full-trajectory quality or speed from local paired logits.
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import math

REQUIRED = ("sequence_id", "seed", "config_id", "policy", "gen_ppl", "latency_ms", "compute_units")


def load_rollouts(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in REQUIRED if k not in row]
            if missing:
                raise ValueError(f"line {i}: missing {missing}")
            for key in ("gen_ppl", "latency_ms", "compute_units"):
                if not math.isfinite(float(row[key])) or float(row[key]) <= 0:
                    raise ValueError(f"line {i}: {key} must be positive and finite")
            rows.append(row)
    if not rows:
        raise ValueError("empty rollout file")
    return rows


def audit_rollouts(rows, tolerance=0.02):
    """Pair policies with dense *same sequence + seed + config*, then check budgets.

    A matching seed improves comparisons but does not ensure identical sampling
    randomness after trajectories diverge. Report multiple independent seeds.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")
    groups = defaultdict(dict)
    for row in rows:
        key = (str(row["sequence_id"]), str(row["seed"]), str(row["config_id"]))
        policy = str(row["policy"])
        if policy in groups[key]:
            raise ValueError(f"duplicate rollout group/policy {key}, {policy}")
        groups[key][policy] = row
    comparisons = []
    for key, policies in groups.items():
        if "dense" not in policies:
            raise ValueError(f"missing dense baseline for {key}")
        dense = policies["dense"]
        for policy, candidate in policies.items():
            if policy == "dense":
                continue
            relative_compute = float(candidate["compute_units"]) / float(dense["compute_units"])
            comparisons.append({
                "sequence_id":key[0], "seed":key[1], "config_id":key[2], "policy":policy,
                "realized_compute_fraction":relative_compute,
                "delta_gen_ppl":float(candidate["gen_ppl"])-float(dense["gen_ppl"]),
                "absolute_delta_gen_ppl":abs(float(candidate["gen_ppl"])-float(dense["gen_ppl"])),
                "speedup_measured":float(dense["latency_ms"])/float(candidate["latency_ms"]),
            })
    by_group = defaultdict(dict)
    for row in comparisons:
        key = (row["sequence_id"],row["seed"],row["config_id"])
        by_group[key][row["policy"]] = row
    matched = []
    for key, policies in by_group.items():
        if "uniform" not in policies or "sensitivity" not in policies:
            continue
        u,s = policies["uniform"],policies["sensitivity"]
        budget_gap = abs(u["realized_compute_fraction"]-s["realized_compute_fraction"])
        matched.append({"sequence_id":key[0],"seed":key[1],"config_id":key[2],
                        "budget_gap":budget_gap, "budget_matched":budget_gap<=tolerance,
                        "uniform_abs_delta_gen_ppl":u["absolute_delta_gen_ppl"],
                        "sensitivity_abs_delta_gen_ppl":s["absolute_delta_gen_ppl"],
                        "sensitivity_minus_uniform":s["absolute_delta_gen_ppl"]-u["absolute_delta_gen_ppl"]})
    return {
        "scope":"measured full-generation comparisons; not local-probe estimates",
        "budget_tolerance":tolerance,
        "comparisons":comparisons,
        "uniform_vs_sensitivity":matched,
        "n_budget_matched":sum(x["budget_matched"] for x in matched),
        "n_not_budget_matched":sum(not x["budget_matched"] for x in matched),
        "warnings":["compute_units must be an identically measured quantity for every policy",
                    "same seed alone may not couple randomness after divergent trajectories",
                    "generative perplexity is a noisy output-quality measure; report repetitions and other metrics"]
    }


def audit_file(input_path, output_path, tolerance=0.02):
    result=audit_rollouts(load_rollouts(input_path), tolerance=tolerance)
    output=Path(output_path);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result, indent=2),encoding="utf-8")
    return result
