"""Generate and evaluate transparent synthetic or externally-probed real traces."""
import argparse
import json
from pathlib import Path
import numpy as np
from .data import read_cases, split_grouped
from .demo_data import generate
from .controller import RiskController, baseline_risk
from .evaluate import evaluate, curve
from .budget import compare_at_matched_probe_counts


def run_experiment(input_jsonl, output_dir, provenance):
    cases = read_cases(input_jsonl)
    train, val, test = split_grouped(cases)
    model = RiskController().fit(train)
    val_scores = model.predict(val)
    # Cost-weighted threshold tuned ONLY on held-out validation sequences.
    choices = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.95)
    def objective(thresh):
        z = evaluate(val, val_scores >= thresh)
        return (1-z["reuse_fraction"]) + 6*z["unsafe_fraction_all"]
    threshold = min(choices, key=objective)
    # Calibrate heuristic to the same validation reuse budget as the learned policy;
    # do not select its threshold on the test set.
    target_reuse_val = evaluate(val, val_scores >= threshold)["reuse_fraction"]
    val_heuristic_scores = baseline_risk(val)
    heuristic_cutoff = float(np.quantile(val_heuristic_scores, target_reuse_val))
    learned = model.predict(test)
    heuristic = baseline_risk(test)
    periodic_refresh = np.asarray([int(c["age"]) % 3 == 0 for c in test], dtype=bool)
    summary = dict(provenance=provenance, label="offline matched-input diagnostic; not a GPU speed benchmark",
                   train_rows=len(train), val_rows=len(val), test_rows=len(test),
                   train_sequences=len(set(c["sequence_id"] for c in train)),
                   validation_threshold=threshold, heuristic_matched_budget_threshold=heuristic_cutoff,
                   target_validation_reuse_fraction=target_reuse_val,
                   policies={
                       "dense": evaluate(test, np.ones(len(test), dtype=bool)),
                       "always_reuse": evaluate(test, np.zeros(len(test), dtype=bool)),
                       "periodic_3": evaluate(test, periodic_refresh),
                       "learned": evaluate(test, learned >= threshold),
                       "cheap_margin_age": evaluate(test, heuristic >= heuristic_cutoff),
                   })
    # Strictly matched number of diagnostic probes. This is NOT matched actual compute.
    matched_probe_counts = compare_at_matched_probe_counts(test, {
        "learned": learned, "cheap_margin_age": heuristic,
        "periodic_age": np.array([float(c["age"]) for c in test]),
    }, refresh_fractions=(0.25, 0.5, 0.75))
    results = dict(summary=summary, matched_probe_counts=matched_probe_counts,
                   curves=curve(test, learned, "learned") + curve(test, heuristic,"cheap_margin_age"),
                   sample_cases=[dict(step=c["step"], token_id=c["token_id"],
                                      label_flip=c["label_flip"], last_margin=c["last_margin"],
                                      new=c["newly_revealed"], kl=c["kl"],
                                      certified_same=c["certified_same"]) for c in test[:20]])
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    (out/"results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        for name in ("learned", "cheap_margin_age"):
            pts = sorted((r for r in results["curves"] if r["policy"] == name),
                         key=lambda r: r["reuse_fraction"])
            ax.plot([p["reuse_fraction"] for p in pts], [p["unsafe_fraction_all"] for p in pts],
                    "-o", label=name, markersize=4)
        ax.set(xlabel="Reuse fraction (idealized)", ylabel="Unsafe reuses / all cases",
               title="Offline policy trade-off — " + provenance)
        ax.legend(); fig.tight_layout()
        fig.savefig(out/"risk_tradeoff.png", dpi=160)
        plt.close(fig)
    except ImportError:
        pass
    return summary


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    demo = subs.add_parser("demo", help="Build SYNTHETIC demo and smoke-test analysis")
    demo.add_argument("--out", default="results/demo")
    run = subs.add_parser("analyze", help="Analyze REAL cases exported in TRACE_SPEC.md")
    run.add_argument("--input", required=True)
    run.add_argument("--out", default="results/real")
    args = parser.parse_args()
    if args.command == "demo":
        p = Path(args.out)
        n = generate(p/"synthetic_cases.jsonl")
        s = run_experiment(p/"synthetic_cases.jsonl", p, "SYNTHETIC_DEMO")
        print(f"Generated {n} synthetic pairs. Not an MDLM result.")
    else:
        s = run_experiment(args.input, args.out, "USER_EXPORTED_REAL_PROBES")
    print(json.dumps(s, indent=2))

if __name__ == "__main__":
    main()
