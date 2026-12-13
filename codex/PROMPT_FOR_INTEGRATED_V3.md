# Codex implementation request: integrate and validate the REAL summer MDLM fork

You are working in this **already integrated** repository. User-provided original code exists under `external/summer-mdlm/`; measured August CSVs exist under `data/summer/`. Do not claim source access is missing, clone a different fork, or substitute synthetic results for measurements.

Goal: a reliable, minimal extension supporting the educational blog **When Should AI Rethink a Word?**. The main scientific question is whether a small stale-state intervention affects other tokens via attention, later residual layers, or later denoising steps.

Required order:
1. Read `docs/VERIFIED_SUMMER_AUDIT.md`, `docs/NEXT_GPU_RUN.md`, the source `LICENSE`, `models/dit.py`, `scripts/phase2b_sensitivity.py`, `scripts/phase4a_selective_refresh.py`, and `scripts/phase5_budgeted_refresh.py`. Inspect generated `results/summer_verified/summary.json`.
2. Keep `external/summer-mdlm/` as the archived original source; create small, clearly named extension scripts rather than rewriting original methods in place.
3. Run `python scripts/analyze_summer_evidence.py` and `python -m pytest -q` on CPU first. Do not attribute these historical records to a new model run.
4. E0: restore real checkpoint (ZIP has only Git LFS pointer) and test dense baseline parity. Preserve configs and log all tensor shapes, seeds and checkpoint hash. Fix baseline mismatch before caching trials.
5. E1: test single-block interventions on exact fixed input. Verify invariant: editing **revealed token** representations AFTER the **last attention block** does not change logits of other masked positions. This is an experiment-specific negative control, not a universal statement that the last block is unimportant.
6. E2: implement a one-time stale intervention vs repeated stale interventions on matched trajectories with logged randomness. Record generation-level output and actual compute cost. Add no unverifiable performance claims.
7. E3: compare policies at equal realized refresh/compute counts. Phase 5's original `b50` nominal budget yielded ~50.0% vs ~39.8% actual optional refresh; its `b25` yielded ~25.0% vs ~20.0%. Design around this mismatch.
8. For every changed claim or metric, add a test or data provenance and make the blog's interactive visuals clear for non-experts.
9. Keep a log: AI suggestion → whether correct → independent test/evidence → user's engineering correction. Report errors faithfully, not invented hallucinations.

Constraints: Do not use final-step labels, fresh recomputation, or output KL from a future step as online controller features. They would leak information or erase computational savings. `ddpm_cache` sampler-level output reuse is not layer KV reuse. For numerical claims distinguish FLOPs, executed operations, kernel time, wall time, and PPL. Do not present generated samples as exact parity without a controlled random stream.
