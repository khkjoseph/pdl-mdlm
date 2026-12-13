# Codex agent guidelines — MDLM Rethink

Mission: build an accessible, scientifically honest educational website about cache reuse in masked diffusion language models. Do not train a new foundation model.

Scientific invariants:
- Distinguish official `ddpm_cache` OUTPUT-prediction reuse from Transformer-layer KV caching.
- Real 'fresh vs stale' logits MUST come from the exact same sampling input and timestep.
- A hidden-state forward hook is a **diagnostic**, not a fast KV cache.
- Never use current drift, KL or dense logits as a feature of an online refresh policy.
- Split train/val/test by sequence_id.
- Avoid reporting 'speedup' unless a CUDA-synchronized benchmark with wall-clock time was run.
- Synthetic demo output must visibly remain SYNTHETIC, not scientific results.
- Keep beginner text accessible; 'Under the hood' may contain formulae.

When integrating summer code:
1. Inspect the fork and pin the exact commit; keep weights and samples out of git.
2. Identify backbone block shape; write a one-step dense/stale intervention test.
3. Export rows according to docs/TRACE_SPEC.md.
4. Run grouped analysis, add plots, and test negative controls.
5. Add a reproducible command to README; don't hide integration requirements.

Accept when pytest passes, initial demo runs without checkpoint, site works with saved JSON, and real experimental claims reference real logs only.
