def plots(out, rows, examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import SymLogNorm

    def save(name):
        if examples[0].get("synthetic"):
            plt.gcf().suptitle("SYNTHETIC CPU DEMO  ·  Untrained toy Transformer  ·  No MDLM weights",
                               color="#993d13", fontweight="bold", y=1.07)
        plt.savefig(out / (name + ".png"), dpi=160, bbox_inches="tight")
        plt.close()

    e = examples[0]
    j = e["source_position"]
    target = min(e["positions"], key=lambda k: abs(k-j))
    n = len(e["groups"])
    values = np.array([r["delta_l2"] for r in rows if r["example_id"] == 0]).reshape(12, 3, n)
    start = min(max(j-9, 0), max(n-19, 0))
    idx = range(start, min(start+19, n))
    fig, ax = plt.subplots(figsize=(10, 7))
    grid = values[:, 2, idx].T
    im = ax.imshow(grid, cmap="viridis", aspect="auto", norm=SymLogNorm(1e-4))
    ax.set_yticks(range(len(idx)), [f"{k}  {e['labels'][k]!r}" for k in idx], parse_math=False)
    for k, label in zip(idx, ax.get_yticklabels()):
        label.set_color({"source":"#be430a","masked":"#0066ad"}.get(e["groups"][k], "#334455"))
    ax.set_xticks(range(12), range(1,13))
    ax.set(xlabel="Block output (1–12)", ylabel="Token position (zero-based)",
           title=f"Example 1 · {len(idx)} of {n} tokens · orange = reveal · blue = still masked")
    fig.colorbar(im, label="Per-token L2 change (symmetric log scale)")
    save("heatmap_token_by_layer")

    fig, axes = plt.subplots(2, figsize=(10,6), sharex=True, constrained_layout=True)
    for ax, k, role in zip(axes, (j,target), ("Reveal","Nearest remaining mask")):
        for point, label in enumerate(("Input", "After attention residual", "After MLP residual")):
            ax.plot(range(1,13), values[:, point,k], "o-", label=label)
        ax.set(title=f"{role} · position {k} · example 1 of {len(examples)}", ylabel="Per-token L2 change")
    axes[0].legend(fontsize=8)
    axes[1].set(xticks=range(1,13), xlabel="Block (depth, not elapsed time)")
    save("block_decomposition")

    layers = [p["layer"] for p in e["patches"]]
    means = [np.mean([x["patches"][i]["output_kl"] for x in examples]) for i in range(len(layers))]
    fig, ax = plt.subplots(figsize=(8,4))
    ax.bar([str(l+1) for l in layers], means, color="#11796d")
    ax.set(xlabel="Patch after block (1–12)", ylabel="Mean per-example KL (nats)",
           title=f"Fresh → patched · {len(examples)} examples · {sum(len(x['positions']) for x in examples)} masked targets")
    save("patch_effect_vs_layer")

