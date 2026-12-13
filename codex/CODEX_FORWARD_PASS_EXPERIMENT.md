# Codex task: Trace information flow through an actual MDLM Transformer

> **Paste this entire file into Codex, or place it in the repository and ask Codex to implement it.**
>
> **Priority:** produce one honest, visually understandable, real-model experiment for the CSED490E interactive blog. Do not build a new cache policy, retrain the model, or turn this into a large research benchmark.
>
> **Blog goal (main text <= 1,200 words):** Show how revealing one word changes other words' internal representations through **bidirectional attention**, how a **per-token MLP and two residual paths** transform those representations through successive layers, and why ordinary **autoregressive KV caching** cannot simply be copied into MDLM.

## 0. Workspace and source of truth

The student's summer code originates from `https://github.com/khkjoseph/mdlm-optimization`, supplied as `mdlm-optimization-mdlm_opt.zip` (branch/snapshot `mdlm_opt`). In the previously prepared **integrated project**, its original files are archived under:

```
external/summer-mdlm/
  models/dit.py
  diffusion.py
  scripts/phase2b_sensitivity.py
  scripts/phase3b_kv_reuse.py
  scripts/phase4a_selective_refresh.py
  scripts/phase5_budgeted_refresh.py
```

If working from the original ZIP rather than the integrated project, those paths are at the top level of `mdlm-optimization-mdlm_opt/`. **Inspect actual files and adjust paths, do not invent APIs.** Existing supporting files in the integrated project: `docs/NEXT_GPU_RUN.md`, `docs/VERIFIED_SUMMER_AUDIT.md`, `data/summer/phase2b_sensitivity.csv`, `scripts/analyze_summer_evidence.py`.

**Read first:**
1. `models/dit.py`: `DIT.forward`, `DDiTBlock.forward`, `DDitFinalLayer.forward`.
2. `scripts/phase2b_sensitivity.py`: `_make_pair`, `_capture_forward`, `_stale_forward`, `analyze_batch`.
3. `diffusion.py`: model initialization, `_compute_loss`, and `validation_step` (existing `MDLM_PHASE2B` flag).
4. Existing tests and project README. Preserve previous experiments and results.

**Verified architectural details from the uploaded code:**
- `DIT` uses **12 `DDiTBlock`s**, hidden width 768, 12 heads for `mdlm-owt`; config `model_length=1024`.
- `DDiTBlock.forward(x, rotary_cos_sin, c, seqlens=None)` applies AdaLN modulation; projects Q/K/V; applies rotary embeddings; invokes `flash_attn_varlen_qkvpacked_func(..., causal=False)`; adds a **gated attention residual**; applies a per-token GELU MLP; adds a **gated MLP residual**.
- `model.backbone.backbone.blocks` is the path used by Phase 2B, when the same model wrapper is loaded.
- Phase 2B already uses forward hooks to replace block outputs. Reuse its technique for the intervention portion instead of modifying model weights.
- The uploaded `checkpoints/mdlm-owt/model.safetensors` is a **Git LFS pointer**, not the real ~679 MB weights. Before GPU runs obtain the actual checkpoint legitimately, validate size and model provenance, and fail clearly if missing. The local `time_conditioning` setting in the model config is false; inspect actual sigma handling before attributing any differences to timestep conditioning.

## 1. Research question (do not silently change)

**When a previously masked token becomes visible, how does its information influence other token representations within one Transformer block and across 12 residual Transformer blocks?**

Secondary: if we substitute an older representation of that token after block `l`, which still-masked predictions change? This tests causal influence of one representation *at a specific intervention location* and provides a structural explanation for caching difficulty.

Do **not** claim that an attention weight alone measures causal influence, that an induction head has been discovered in the model, or that this test measures production KV-cache speedups. Induction heads may appear as a short *separate conceptual illustration* of cross-layer composition, not as a measured finding.

## 2. Experiment A: controlled one-token reveal (observational trace)

Implement this first. For each held-out validation example:

1. Start with real unmasked token IDs `x0`, valid positions, and a fixed reproducible seed. Use the SAME batch, same valid positions, same model checkpoint, model in `eval()` mode, `torch.no_grad()`/`inference_mode()`, and identical dtype and fixed diffusion noise level `sigma` for both passes.
2. Produce `x_before` containing several `[MASK]` tokens. Choose **one non-padding, currently masked position `j`** and create `x_after = x_before.clone()` with only `x_after[0,j] = x0[0,j]`. Verify Hamming distance = 1 at valid positions and a nonempty set of other still-masked positions `M`. Use a fixed seeded procedure for constructing the mask; if adapting Phase 2B `_make_pair`, modify it so there is exactly **one** reveal and **sigma is held fixed**. This is a diagnostic, teacher-forced reveal, *not* necessarily a sampled denoising transition.
3. Evaluate `model(x_before, sigma)` and `model(x_after, sigma)` with the SAME `sigma` (shape should match what `diffusion.py` passes to the wrapper). The primary contrast isolates the effect of the newly revealed token rather than conflating it with a different timestep. A secondary authentic adjacent-time experiment may be added **only after** this controlled version works and should be labeled separately.
4. Instrument each `DDiTBlock.forward` to trace these points **for every token**:
   - `block_input`: input hidden matrix before normalization.
   - `after_attention`: hidden matrix **after gated attention residual addition** (not merely the raw `flash_attn` result).
   - `after_mlp`: hidden matrix **after gated MLP residual addition** (= block output).
   - Optional: `attention_update = after_attention - block_input` and `mlp_update = after_mlp - after_attention`.
   - Also save `embedding_input` before the first block and output logits or log-probs from the model's public forward path at the still-masked positions.
5. Prefer minimally invasive **observational instrumentation**, e.g. an optional `trace_callback` in the block called only in trace mode, or tightly scoped hooks. Do not reimplement/rearrange FlashAttention or change any arithmetic in the normal path. If editing the block, preserve its original behavior for the default path. Do NOT compute attention matrices unless offering an independently verified optional diagnostic (FlashAttention does not expose its per-head attention weights directly).
6. Store captured tensors only as much as needed: compute per-token/per-layer metrics immediately and move to CPU float32; optionally save one selected example's reduced hidden vectors. Avoid saving all QKV or `[B, N, vocab]` arrays for every layer. Release hooks in a `try/finally` and ensure no hooks leak into future runs.

### Measurements

At each layer `l`, for token `i`, compare `before` vs `after` at each recorded point:

- `delta_l2(i,l,point) = ||h_after - h_before||_2`.
- `cosine_distance(i,l,point) = 1 - cosine(h_after, h_before)` with explicit zero-norm handling.
- Mark source token `j` distinctly from still-masked target positions and previously visible positions.
- At the final model output: top-1 disagreement and `KL(p_before || p_after)` on the still-masked set `M` (use float32 normalized log-probs and numerically stable KL). Unlike the summer stale-reuse comparison, **both output distributions here are legitimate different contexts**; label that difference clearly.
- Report counts and denominator of still-masked positions; no percentages without denominators.

**Interpretation rule:** These paired-run changes reveal where effects of *new contextual information* appear; they are **not by themselves proof of which attention head caused the effect**. Changes in residual/MLP outputs are transformations of information already mixed by attention; a positionwise MLP does not directly communicate between token positions.

## 3. Experiment B: causal patch (minimal extension of summer Phase 2B)

On a fixed current input `x_after` and fixed sigma, take a cached hidden value from the `x_before` pass at the **newly revealed position `j`**. For each selected block output `l` (initially indices `0, 5, 11`, optionally all `0..11`):

1. Run a fresh reference `x_after` and record logits/log-probs on still-masked positions `M`.
2. On another `x_after` forward pass, register a *single* `register_forward_hook` on `blocks[l]`. Copy its output and replace only `[batch=0, token=j, :]` with the previously captured output from `x_before` at that same block. Keep all other positions untouched. Run all later blocks and final vocabulary head normally. Remove hook in `finally`.
3. Measure `KL(reference || patched)` and top-1 disagreement on still-masked positions **only**. Store the patch point, selected token, seed, and denominator.
4. Include **last-block negative control**: if we patch only the newly revealed position *after* block index 11 and evaluate logits at other masked positions, the final positionwise output layer should leave those other positions' logits unchanged up to numerical tolerance. This does not imply the last block can be skipped.
5. Include a **no-op patch** (replace the block output with its own freshly captured output, bitwise/near equal) and a **no-change input** control to detect instrumentation-induced effects.

Note difference from the summer Phase 2B: its existing script typically patches **32 previously revealed tokens** with states from an adjacent previous masking level; this experiment patches **one newly revealed token** at a fixed sigma. Do not present the two as equivalent or assume the summer CSV already measures this exact experiment.

## 4. Optional: a *single-head* attention-view diagnostic (only after A and B pass)

If practical, for ONE block/head and a small set of query tokens, use the actual modulated Q/K projections plus the model's RoPE, construct corresponding scaled dot-product attention probabilities, and plot the top-k keys for those queries before/after reveal. Numerically check that these projections correspond to the fused path. If this cannot be verified without changing model behavior, omit it. Present attention weights as **where the head looks**, not proof of an information pathway. Do not call any head an "induction head" without a separate matching/ablation test.

## 5. Files to implement

Keep original summer files intact as far as possible. Suggested paths within the project:

```
external/summer-mdlm/scripts/forward_information_flow.py   # new entry point
external/summer-mdlm/scripts/forward_trace_helpers.py     # new capture/patched-forward helpers
# optional tiny, backward-compatible tracing callback in:
external/summer-mdlm/models/dit.py
scripts/export_forward_trace_to_site.py                   # convert summary to compact browser JSON
site/data/forward_information_flow.json                   # measured data only (generated)
results/forward_information_flow/                       # figures, CSV, metadata

tests/test_forward_trace.py                               # CPU-only toy block and patch controls

docs/FORWARD_TRACE_RUN.md                                 # actual commands & interpretation
```

If the original fork is not under `external/`, use its root-relative paths instead. Do not write scripts that hard-code the developer's machine paths.

### CLI contract to implement and document

```
python scripts/forward_information_flow.py \
  --checkpoint checkpoints/mdlm-owt \
  --num-examples 3 --seed 123 \
  --mask-fraction 0.5 \
  --patch-layers 0,5,11 \
  --output-dir experiments/forward_information_flow
```

**This is a required interface to implement, NOT a command known to work yet.** Use the existing Lightning/Hugging Face model loading and OpenWebText validation machinery after inspecting it, rather than inventing `load_model()` helper functions. When necessary, integrate as a flag in `validation_step` (as Phase 2B does) and provide the actual Hydra command instead; document why. No massive dataset download is required for a minimum smoke test if an existing validation batch is accessible. If a custom sentence is added, use it only as an explicitly labeled illustration separate from held-out evidence.

### Outputs (stable contract)

- `metadata.json`: source commit or snapshot, checkpoint source + SHA256, exact config, GPU, dtype, versions, seed, token selection rule, sigma, data split, note `teacher_forced_single_reveal=true`.
- `trace_rows.csv`: `example_id,seed,stage,sigma,source_position,source_token_id,layer,point,token_position,token_group,delta_l2,cosine_distance` (stage can be `fixed_sigma`).
- `patch_rows.csv`: `example_id,seed,source_position,layer,n_masked_eval,output_kl,top1_disagreement`.
- `summary.json`: counts, aggregate statistics, provenance, any failed controls.
- `heatmap_token_by_layer.png`: **per-token changes across depth**, mark revealed source token and masked positions.
- `block_decomposition.png`: for selected token(s), compare differences at `block_input`, `after_attention`, `after_mlp`; make clear that magnitude at successive points is not a measure of time spent.
- `patch_effect_vs_layer.png`: change in other masked-token predictions if source-token representation is replaced after different blocks.
- `site/data/forward_information_flow.json`: compact browser-ready subset with readable labels; do not claim traces are live inference. Only emit this as REAL data after a successful model run. No synthetic data in this file.

Plots must label which quantity is measured, axes, layer numbering (human-facing 1–12 vs zero-based indices), n, and whether values are per-token, per-example or aggregate.

## 6. Verification, counterexamples, and tests

**Must-pass acceptance checks:**

1. Running without the actual model weights fails with an actionable message; do not silently fall back to random weights or synthetic observations.
2. In a tiny CPU unit test, no-change input creates zero recorded difference and no-op patch leaves predictions unchanged.
3. Exactly one token differs between `x_before` and `x_after`, with identical sigma, token positions, and model evaluation mode.
4. Trace instrumentation does not alter forward outputs (`model.eval()`, same tensor, hooks absent vs enabled) beyond measured numerical tolerance.
5. Trace shapes are correct and block decompositions are numerically consistent: `after_attention = input + gated_attention_update`, `after_mlp = after_attention + gated_mlp_update` (allow floating-point tolerance).
6. Final-block patch of one revealed source-token output leaves logits at other positions unchanged under the positionwise output head (up to tight measured tolerance). If this fails, investigate the actual output path or hooks; do not hide it.
7. Recorded `KL` values are finite and nonnegative within numerical tolerance; don't clip large negative values without investigating normalization.
8. No GPU OOM on one sample of model length 1024; support small number of examples and reduced trace capture.
9. Existing baseline scripts/tests still pass; all changes optional and default-off.
10. `README` contains exact commands *actually run* and flags which experiments were not executed. Do not report a benchmark result before running the model.

## 7. Blog presentation requirements

The eventual public blog article must be **at most 1,200 words** of main prose, structured around what a non-expert learns:

1. **What can a word see?** (causal vs bidirectional attention; interactive mask)
2. **How does one block update a word?** (attention gathers; MLP transforms; residual preserves a pathway)
3. **How do the effects travel through 12 blocks?** (interactive token × layer plot based on the new real trace)
4. **Why can't we just reuse old K/V?** (changing context can invalidate old representations; summer evidence and an honest single-token intervention)
5. **What does the experiment not prove?** (not an induction-head identification, not a full speed benchmark, no claim that attention weights are causal explanations)

Keep the mathematical formulas in a compact optional "Under the hood" section. Use model-generated values only after a real run; otherwise use clearly marked diagrams and already verified historical summer results. The main story is **Transformer structure**; the caching question is the motivation and application.

## 8. Deliver work, not only a plan

Implement the script(s), unit tests, CLI or Hydra entry point, measured-data export, figures, and run guide. Run CPU tests and a GPU smoke test **if checkpoint/GPU are available**. If unavailable, state blockers and produce the complete runnable implementation and toy-unit-test outputs without fabricating measured MDLM results. Provide a brief completion report: changed files, exact test commands, actual outcomes, limitations, and next GPU command.

Keep an **AI Collaboration audit note**: AI proposal → potential mistake/assumption → independent check → correction, with actual evidence. Examples worth checking: accidental changes in sigma, normalization and AdaLN gates being omitted from a trace, per-position head independence, and treating an illustrative attention map as proof of causation. Do not invent hallucinations for the report.
