> **UPDATE:** The original summer repository was supplied and its source plus recorded CSVs are now available. See `docs/VERIFIED_SUMMER_AUDIT.md`; earlier source-access caveats below are historical.

# Summer MDLM follow-up: **Does a small local error stay small?**

## Source and provenance

User-provided summer blog: *Does D-LLM Have to Rethink All Tokens Every Step?*, pp. 1–10, repository URL <https://github.com/khkjoseph/mdlm-optimization>. The GitHub URL was supplied, but this scaffold was **not** merged with the remote code: this environment could not access the repository. Copy or clone the summer repo to `external/summer-mdlm/` and confirm its exact commit before claiming integrated experiments.

### What the summer blog actually found

- Phase 2: newly revealed tokens had much larger K/V/H drift than previously revealed ones (H drift ~0.3432 vs ~0.00293). Across settings, drift–KL correlation ~0.34 globally, ~0.65–0.85 within layer. This demonstrates heterogeneity, **not a proof of safe reuse**.
- Phase 2B: local replacement of 32 previously revealed hidden states yielded ~0.96% mean top-1 disagreement, with reduced disagreement late in diffusion. The 32-token intervention is a specific local condition.
- Phase 3: the reported late-only reuse differed less from a dense run than broad uniform reuse, but some K/V variants recomputed K/V *before* substituting older values, so they are quality diagnostics, **not speedups**.
- Phase 4: approx. 21.4% estimated combined compute reduction (8.0% Transformer + 13.4% sparse vocabulary head), not a 21.4% measured speedup. Dense phase-4 reproduction did not match official output; debug baseline parity before causal quality claims.
- Phase 5: uniform vs sensitivity allocation were compared at equal target budgets but not equal *realized* refresh fractions. Sensitivity improved some points but failed at the aggressive budget. The blog explicitly concludes local sensitivity is insufficient to predict the best global allocation.

## Updated beginner's question

**When AI reuses an old calculation, can one small mistake change the whole sentence?**

## Technical research question

**How do stale-state perturbations propagate through Transformer residual blocks and repeated diffusion steps, and when does a local risk estimate fail to predict full-generation degradation under equal realized compute budgets?**

This is a mechanism-based *analysis/replication* project, **not** a claim of inventing adaptive caching. dKV-Cache, Elastic-Cache, SPA-Cache, and learned cache schedules already exist. The useful contribution here is to connect model mechanics and rigorous measurement to a beginner-accessible explanation.

## Three scientific connections (not merely more buzzwords)

1. **Transformer self-attention.** In MDLM, an input change at one position can change the context used by *all* positions. In an AR causal decoder, older-position K/V states are independent of future tokens; no analogous exact invariance follows in a full-bidirectional MDLM. Distinguish exact sampler-state reuse (`ddpm_cache`) from approximate layer-level K/V reuse.

2. **Residual networks.** For a pre-norm residual block, `h_next = h + F(h)` (simplified notation). Perturbing the input by `δ` gives, locally, `δ_next ≈ [I + J_F(h)] δ`. This identity term does **not** prove that perturbations explode or disappear. Test empirical amplification / attenuation across blocks. Also track the position affected, since attention couples different tokens. A residual connection acts *within a network evaluation*, whereas stale cache reuse acts *between denoising evaluations*; do not conflate them.

3. **Diffusion across steps.** The model runs again on an evolving partially masked sequence. A local one-step substitution is not the same as a complete altered sampling trajectory: caching changes logits, which can change selected tokens, which change later inputs. Discrete token selections mean we should measure full rollouts, not mechanically multiply layer-wise Jacobians through sampled text.

Other course concepts: cross-entropy/KL measure probabilistic consequences; train/validation/test and budget matching prevent overclaiming; supervised risk predictors are optional **only after** the mechanism study, not the main result.

## Minimal experiment matrix (priority order)

**E0: Baseline parity (mandatory).** Reproduce the original DDPM dense sampler with a shared checkpoint, fixed input, steps, seed, tokenizer and schedule. The summer report says `phase4_dense` did not match; fix parity first. Do NOT compare cache methods if baseline is already different.

**E1: Local influence (low cost).** On a frozen MDLM timestep state and fixed layer, replace one token/group with older states. Measure (a) representation drift, (b) output KL on masked targets, (c) top-1 disagreement, (d) destination-token influence. Compare early/middle/late layers, newly unmasked versus previously unmasked tokens. Optional: compare `||δ_after|| / ||δ_before||` across real residual blocks. This is not a speed test.

**E2: Local vs full rollout (most important).** Compare a single-step stale intervention followed by dense decoding with the same policy repeated over all future steps. Run seeds and sequences in parallel. This directly tests whether local proxy quality predicts terminal deviation. Use an external quality evaluator or paired generation quality indicators and report uncertainty. Same-seed stochastic runs can diverge; compare paired aggregates, not identical words or assumed identical random paths.

**E3: Fair policy comparison (extension).** Compare uniform and sensitivity-based refreshing at 25/50/75% realized refresh budgets, **using the same eligible opportunities**. First match exact numbers of diagnostic probes in the cheap offline setting (`mdlm_rethink.budget`); this is NOT identical FLOPs. For whole-generation experiments, export true realized `compute_units`, measured latency, and check budget gaps using `scripts/audit_rollouts.py`. If realized budgets differ, clearly label comparisons unmatched rather than choosing a winner.

## End-to-end rollout JSONL input contract

One row per generated sequence, policy, and seed, with the **same checkpoint and config_id**:

```json
{"sequence_id":"s0001","seed":42,"config_id":"owt_ddpm_s100_len256","policy":"dense","gen_ppl":68.5,"latency_ms":2500,"compute_units":100.0}
{"sequence_id":"s0001","seed":42,"config_id":"owt_ddpm_s100_len256","policy":"uniform","gen_ppl":70.1,"latency_ms":2300,"compute_units":75.0}
{"sequence_id":"s0001","seed":42,"config_id":"owt_ddpm_s100_len256","policy":"sensitivity","gen_ppl":69.4,"latency_ms":2400,"compute_units":75.3}
```

These are **SCHEMA EXAMPLES with invented numbers**, not measurements. `compute_units` must have the same definition across policies (e.g., profiled FLOP estimate, explicit token-layer-forward cost, or actual accounted operations). Do not substitute requested target fraction for realized fraction. Use `python scripts/audit_rollouts.py --input <your file> --out results/rollout_audit.json` to validate the comparisons. Full-generation perplexity, if used, is noisy; add multiple seeds, matched external evaluator, and representative text.

## Minimum blog story (avoid explaining 12 technical terms first)

1. A sentence with blanks fills in over rounds. (Diffusion.)
2. Every word can affect the others. (Bidirectional attention.)
3. Inside the model, each layer adjusts its running representation. (Residual stream.)
4. If we reuse yesterday's adjustment, one step may appear safe—but later steps may react differently. (Local vs global.)
5. Let the reader choose which parts to refresh; show a marked distinction between an illustrative toy and measured MDLM results. (Learning, fairness and systems trade-offs.)

Keep derivations, matrices, and `K/V/Q` for an expandable "For curious readers" section. Explain the real result as **a limit of local prediction**, not a new hardware speedup.

## Falsifiable outcomes

- **H1 (expected, not guaranteed):** A perturbation's effect varies by layer/token state; numerical drift alone poorly ranks globally important updates.
- **H2 (expected, not guaranteed):** A method that looks good on one-step probes may degrade after repeated rollout.
- **H3 (open):** At equal *realized* computation, an information-aware rule may improve on uniform allocation at moderate budgets, but may fail at tight budgets.
- **H4 (from summer, verify on current code):** Reduced nominal computations can still have negative wall-clock speedup due to irregular GPU execution.

A null result that rejects H2 or H3 is legitimate if the experimental protocol is fair.
