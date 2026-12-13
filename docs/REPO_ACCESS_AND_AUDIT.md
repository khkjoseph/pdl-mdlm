> **SUPERSEDED DEC 11, 2026:** This earlier document was written before the original summer ZIP was uploaded. Source is now available at `external/summer-mdlm/`. See `docs/VERIFIED_SUMMER_AUDIT.md` for verified conclusions.

# Source availability and AI verification log

- User-supplied repository: https://github.com/khkjoseph/mdlm-optimization
- Source read: attached 10-page summer blog, *Does D-LLM Have to Rethink All Tokens Every Step?*.
- Source **not yet read**: actual GitHub files and commit history. Browser access failed and shell networking cannot resolve GitHub in this environment. Do not write that the GitHub code was reviewed or integrated.
- Working project: originally scaffolded in this conversation (`mdlm-rethink-repository.zip`), updated here as v2. Contains **synthetic analysis**, no real MDLM inference or measured wall-clock performance.

## High-value corrections to verify with original code

1. **Exact vs approximate cache:** official MDLM `ddpm_cache` caches prediction output for unchanged state; it is not an approximate per-layer K/V cache. Confirm sampler branches in upstream and summer fork.
2. **Base-model parity:** summer Phase 4 noted `phase4_dense` did not exactly reproduce official MDLM. Compare identical RNG/time schedule/config and record discrepancy before interpreting Δ generated perplexity.
3. **Local → global invalid inference:** small KL in one intervention is not proof that repeated substitutions yield small final quality error. Run E2 in `SUMMER_EXTENSION.md`.
4. **Compute vs latency:** estimated FLOP saving does not equal measured GPU speedup. Log both and show negatives if present.
5. **Matched realized budgets:** Phase 5 had unmatched realized refresh fractions; use exact counts in offline diagnostic and actual `compute_units` in full-generation analysis.
6. **Residual simplification:** `h + F(h)` is a *within-model* shortcut, not a cache between denoising steps. A Jacobian-product argument is a local approximation that may fail at token selection boundaries.
7. **Training leakage:** do not use same sampled sentence at multiple denoising stages in train and test as independent examples; split by sequence ID.

## AI collaboration entry example (mark as planned until reproduced)

- AI suggestion: Use per-token local KL as the sole refresh priority.
- Source-based challenge: The uploaded summer Phase 5 says this failed to consistently improve full generation and had unmatched realized budgets.
- Human correction: Require full-trajectory comparisons and equal realized computation before a policy comparison.
- Verification still needed: Run new experiments against the previous repository, document exact commit/seed, insert actual output tables.
