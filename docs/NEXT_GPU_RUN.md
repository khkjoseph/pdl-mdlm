# Next GPU run on the original summer MDLM fork

## Before anything else

The full original code snapshot is at `external/summer-mdlm`. It requires the **original model's** Conda/Python/CUDA/FlashAttention environment. The lightweight analysis package at the project root intentionally does not install those dependencies.

The 679 MB `model.safetensors` is missing because the uploaded file contained only its Git LFS pointer. Obtain the `kuleshov-group/mdlm-owt` pretrained checkpoint from its legitimate provider, for example with `hf download kuleshov-group/mdlm-owt model.safetensors --local-dir checkpoints/mdlm-owt` while in the summer source directory. Check model-provider instructions and hash before trusting the file; path and CLI may need adjustment based on the installed Hugging Face client.

```bash
cd external/summer-mdlm
# Create environment following README.md / requirements.yaml.
# Confirm packages torch, hydra, flash-attn and CUDA are functional.
python ../../scripts/preflight_summer.py
```

If a 12GB TITAN Xp or another older GPU fails BF16/FlashAttention, do not patch precision haphazardly; choose a compatible GPU and record its model. **Never train on a cluster login node.**

## E0: dense baseline smoke test, NOT a measured new result yet

```bash
python main.py \
  mode=sample_eval data=openwebtext-split \
  data.cache_dir="$HOME/.cache/mdlm/data" \
  model=small parameterization=subs backbone=hf_dit \
  model.length=1024 \
  eval.checkpoint_path=checkpoints/mdlm-owt \
  sampling.predictor=ddpm sampling.steps=25 \
  sampling.num_sample_batches=1 \
  loader.global_batch_size=1 loader.eval_global_batch_size=1 \
  loader.eval_batch_size=1 seed=1 +wandb.offline=true
```

Record checkpoint SHA256, dependency versions, GPU model, seed, actual input, raw output and wall time. Run an equivalent original dense path and the `MDLM_PHASE5=1 MDLM_PHASE5_MODE=dense` wrapper on **the same input and sampling random stream**. Fix any mismatch before evaluating selective caching. NOTE: same seed alone may not guarantee paired random-number consumption across different code paths.

## E1: reproducible local intervention

The lightweight `src/mdlm_rethink` package is not the pretrained model; experiments are in `external/summer-mdlm/scripts/phase2b_sensitivity.py` and wired through `diffusion.py`. Study the hook and the mask for original revealed/target positions. Perform fixed-state interventions at selected blocks, including final block 12 as a negative control, and record logits on untouched masked target positions. The existing Phase 2B data is already in `data/summer/`; rerun only for newly needed conditions.

## E2: one-time versus repeated full trajectories (new work)

Extend the sampling wrapper so the same state can be replayed with (a) one stale-state hook then dense subsequent decoding and (b) repeated stale-state use; provide deterministic or recorded denoising random choices where possible. Log **per-run** sequence ID, seed, realized compute, latency, top-1 changes, and a matched external generation evaluator. Do not substitute a one-time KL score for terminal quality. Follow `docs/SUMMER_EXTENSION.md` and `src/mdlm_rethink/rollout_audit.py` output contract.

## E3: normalize realized budgets

The provided `scripts/phase5_budgeted_refresh.py` implements an optional eligible token schedule and records realized refresh. To claim a fair comparison, select policies matched on the same actual eligible opportunities and explicit compute measure, and rerun full generation for **both** policies at that budget. Do not interpolate an unmatched 20% sensitivity run against a 25% uniform run and claim causal superiority.

## CPU-only recorded-evidence analysis (works before checkpoint download)

```bash
# from the project root
python scripts/analyze_summer_evidence.py
python -m pytest -q
python -m http.server 8000 --directory site
```

Existing experimental numbers are **historical August results**, not new inference runs.
