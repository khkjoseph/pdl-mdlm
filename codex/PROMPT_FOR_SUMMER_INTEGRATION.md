> **SUPERSEDED:** Summer source has been integrated. Use `codex/PROMPT_FOR_INTEGRATED_V3.md` instead.

# Codex task: extend the **real summer repo** rather than reimplementing MDLM

Source: https://github.com/khkjoseph/mdlm-optimization
User-provided source blog: *Does D-LLM Have to Rethink All Tokens Every Step?*, 10 pages.
Read `docs/SUMMER_EXTENSION.md`, `docs/REPO_ACCESS_AND_AUDIT.md`, `docs/TRACE_SPEC.md`, and `codex/AGENTS.md` first.

1. Clone the user repository into `external/summer-mdlm` (or use an approved already present local copy), record commit SHA and inspect actual filenames. **Do not invent a module name or assume phase layout from the PDF.** Do not modify upstream source until you identify the currently reproducible sampling and Phase 2–5 commands.
2. Generate an `INTEGRATION_MANIFEST.md` with model/checkpoint/hardware, actual phase-file paths, what runs, what is missing, and any reproducibility blockers. Exclude secrets/large weight files from commits.
3. Reproduce *dense official vs phase4_dense* under identical model, schedule, sequence, seed and logging. The previous report explicitly says outputs diverged. Treat that as a blocking bug for quality-attribution claims. Save a tiny token-by-token mismatch trace.
4. Instrument one fixed-context hidden-state or K/V intervention as implemented by the legacy code. Test tensor shapes, replacement positions, and intended layer. Export same-context dense/stale logits according to `docs/TRACE_SPEC.md`. Include exact provenance and classify whether it is hidden-state, K/V, or output-cache reuse.
5. For the critical new experiment, implement **single-intervention then dense continuation** and **repeated selective-refresh full trajectory** for matched sequences/seeds. Export whole-generation JSONL as in `docs/SUMMER_EXTENSION.md`. Same configuration and actual consumed budget, never target budget alone.
6. Run `python scripts/audit_rollouts.py --input ... --out ...`. Compare uniform and sensitivity only at sufficiently close realized compute. Do not infer new speedups from offline probes.
7. Update the website only with reproducible real results; visibly mark all invented/simulated cases. Surface one intuitive example for the general audience, with optional technical details for Transformer attention, `h + F(h)`, and iterative denoising.
8. Run `python -m pytest -q`. Preserve the previous synthetic demo as a separately labeled smoke test. For every AI error fixed, record original suggestion, counterexample, actual test, correction and changed interpretation in `docs/AI_COLLAB_LOG.md`.

Time constraint: blog due Dec 13 2026. Prioritize a reproducible local-vs-global comparison over implementing a new cache kernel. If the original repo is private/unavailable, document the blocker and do not hallucinate results.
