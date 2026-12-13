# Project hypothesis and reproducible protocol

## Beginner's question
**When should AI rethink a word?**

## Technical research question
**Can a small, cost-aware supervised classifier predict whether reusing a token's previous representation will change masked diffusion language model predictions, and does this outperform cheap fixed heuristics under matched refresh budgets?**

We investigate *risk of incorrect reuse*, not the invention of KV caching. Prior work includes dKV-Cache, Elastic-Cache, SPA-Cache, EntropyCache, and dLLM-Cache. Our contribution can be an original educational replication/analysis of the relationship among representation drift, sensitivity and system cost. Do not claim SOTA.

## Formal definition
For a frozen model, one sampling state x_t, and a fixed denoising time t:
- D = dense logits for a particular target token under full recomputation.
- C = logits under *one controlled stale-state intervention*, identical x_t and t.
- Y = 1[argmax(D) != argmax(C)] is a narrow, deterministic prediction-flip label.
- D_KL(softmax(D) || softmax(C)) captures changes in the full categorical distribution.
- m = top logit minus runner-up logit under D.
- epsilon = ||D-C||_infinity. If 2*epsilon < m, the top-1 class cannot change. This is a diagnostic certificate, not a cheap deployable feature, because obtaining D and C requires oracle runs.

The label is for *fixed-context probes*; it is NOT an end-to-end generation-quality label. Sampling is stochastic; if comparing paths, hold sampling randomness controlled and separately measure complete generations.

## Features that can be used without oracle future computation
- age: steps since cached representation computed
- unmask_age: steps since underlying token was revealed
- newly_revealed: whether a token just changed from mask to visible
- last_margin: top-2 margin from previously available logits
- last_entropy: predictive entropy from previously available logits
- step_fraction: sampling progress
- layer_fraction: selected block depth

**Avoid leakage**: never train a deployed controller on the *current* hidden drift or dense-versus-cached KL, unless computed independently using truly affordable proxies. Those are diagnostics/labels, not features.

## Four experiments (do in this order)
1. Dense reference / baseline: run original MDLM with same steps, length, batch size, checkpoint and seeds; compare ddpm to ddpm_cache, without mislabeling the latter as KV caching.
2. Matched intervention: at selected denoising steps and layers record previous block outputs; at next step insert a stale representation for one token or defined token group; keep input tokens and timestep identical. Save D and C logits for *affected masked targets*, not only the modified token.
3. Supervised risk: labels computed offline from D/C. Split by SEQUENCE (not token). Train logistic risk controller; compare a margin-and-age rule, periodic refresh, always-recompute and always-reuse. Select threshold on validation only. Report reuse_fraction vs unsafe_fraction_all, logit KL, and small-sample uncertainty.
4. If integrated sparse refresh kernels exist in the summer code, run actual end-to-end generation quality and wall-clock latency benchmarks. Without a working sparse kernel, don't claim speedups: idealized token refresh savings is only a proxy.

## Controls and ablations
- new vs unchanged token; time since unmasking
- first/middle/last denoising thirds
- early vs late Transformer block
- sequence length and batch size
- conditional vs same fixed-input re-evaluation; random seed
- heuristic vs tiny trained classifier; remove each controller feature
- threshold sweep on validation and held-out results

## GPU benchmark protocol
- warm up the GPU, synchronize CUDA before/after timed regions
- report median, p10/p90 or bootstrapped CI over repeated runs
- report baseline absolute ms/sequence and peak memory
- separate dense run cost, decision overhead, cache memory traffic
- do not convert FLOPs or token-reuse ratio into measured speedup

## Stop/go gates (Dec 2026)
- Dec 9: synthetic pipeline passes tests, page loads; copy previous summer repo into external/summer-mdlm (do not commit weights).
- Dec 10: first real dense + stale paired logit export. If not available, document the blocker, retain illustration only.
- Dec 11: grouped train/val/test risk curves; add at least one real visualization if probes available.
- Dec 12: have a non-expert test the page; freeze and proofread; AI Collaboration Report.
- Dec 13: submit public blog and oral walkthrough preparation.
- Dec 17: final exam.
- Dec 22: bonus presentation.

## Not novelty claims
The idea of refreshing caches adaptively, using confidence/entropy, and learned online caching policies is represented in recent literature. This study evaluates whether a *small, interpretable controller* adds anything on a specific base MDLM against strong baselines. A null result is valuable if measured carefully.
