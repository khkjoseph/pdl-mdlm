# Paste this into Codex after opening the repository

I am building a POSTECH Deep Learning educational blog due Dec 13, 2026. Please read `codex/AGENTS.md`, `docs/RESEARCH_PLAN.md`, `docs/TRACE_SPEC.md`, then inspect the legacy summer MDLM repository at `external/summer-mdlm` (if present). Do not claim to have measured anything not run. In test-driven increments:

1. Pin and identify the exact MDLM base model, checkpoint and config. Reproduce official ddpm and ddpm_cache sampling using published args or the previously validated summer setup. Log seed, steps, GPU, model commit, checkpoint, wall-clock, VRAM.
2. Build one minimal paired full-forward vs stale-state intervention on an identical masked input and time. Use `src/mdlm_rethink/torch_hooks.py` as a starting point, but make sure the hook targets the actual hidden block; if using cached KV, name that explicitly and test its shape.
3. Export exactly matched logit pairs and only prior-step feature values to `results/real_cases.jsonl`. Do not truncate vocabulary for an exact KL metric. Include >=5 independent sequence IDs; prefer ~30+ if feasible.
4. Run `mdlm-rethink analyze --input results/real_cases.jsonl --out results/real`; compare grouped-split trained controller against periodic and fixed heuristics at matched reuse budgets. Include 3 random split seeds and any uncertainty estimates feasible.
5. Add carefully labeled real-data plots to `site/index.html`; retain distinct SYNTHETIC vs REAL provenance. Keep one beginner-friendly storyline and a secondary expandable technical explanation. Add a short AI Collaboration Report entry for each important AI mistake/test.
6. Check `python -m pytest -q`, run site server, review accessibility and ensure no claims of GPU acceleration without proper measurements.

Stop before a risky model switch or complex kernel rewrite; instead explain the blocker. Time box to make an excellent public site by Dec 13.
