# MDLM Rethink v3 — Integrated summer repository + verified experiments

**GPU update, Dec 12 2026** · [Pretrained MDLM results](results/forward_information_flow/variable_length/README.md) cover three OpenWebText passages at 16–1,024 tokens. The [run guide](docs/FORWARD_TRACE_RUN.md) records the commands. All 16 CPU tests passed.

**Status, Dec 11 2026:** The user's uploaded `mdlm-optimization-mdlm_opt.zip` has now been inspected and integrated as an archived source snapshot, with 93 original source/config/script files under `external/summer-mdlm/`, original August metrics under `data/summer/`, and an interactive website supplemented by a **real-data analysis**. This is **not yet a new GPU experiment or online GitHub publication**. See `docs/VERIFIED_SUMMER_AUDIT.md` for detailed source provenance.

**Blog:** *When Should AI Rethink a Word?* **Technical question:** How do stale-state perturbations influence other token predictions through attention and residual depth, and can they affect subsequent diffusion steps?

## Quick start — historical real data, CPU only

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
PYTHONPATH=src python -m pytest -q
python scripts/analyze_summer_evidence.py
python -m http.server 8000 --directory site
# Visit http://localhost:8000
```

The analysis reads **the original recorded MDLM outputs**, not synthetic approximations. Inspect `results/summer_verified/summary.json` and `results/summer_verified/summer_evidence.png`. `site/data/summer_evidence.json` powers a live interactive view of real layer-by-step measurements. The earlier standalone synthetic risk/controller demo remains explicitly marked *synthetic* in its own section. To populate it, optionally run `mdlm-rethink demo --out results/demo; python scripts/publish_demo_to_site.py`.

## Crucial source files

- `external/summer-mdlm/models/dit.py` — the residual-attention backbone and positionwise vocabulary head.
- `external/summer-mdlm/scripts/phase2b_sensitivity.py` — one-block hidden-state intervention experiment; **diagnostic**, no speed gains.
- `external/summer-mdlm/scripts/phase3b_kv_reuse.py` — replace already-computed QKV values; **diagnostic**, not actual sparse computation.
- `external/summer-mdlm/scripts/phase4a_selective_refresh.py` — real token-selective Transformer operations.
- `external/summer-mdlm/scripts/phase5_budgeted_refresh.py` — original sensitivity and uniform allocation with imperfect realized-budget matching.
- `data/summer/phase2b_sensitivity.csv` — 384 actual observation rows across eight batches, twelve blocks, four stages.
- `data/summer/phase5_runs.csv` — fifteen recorded complete sampling runs.

## Scientific corrections now grounded in uploaded source

1. Previous summer blog's late H-drift entry **0.0000942** does not match the mean **0.000941647** in its raw and summarized Phase 2B CSV. We flag it for correction, not silent reuse.
2. After the **final block**, editing an already-revealed token's output cannot influence *different still-masked tokens*, because the subsequent output head is applied separately to each position. Recorded data show zero output KL on those masked positions in all 32 final-block probes. **This does not show that block 12 can be skipped**.
3. Phase 5 target refresh rates were not realized fairly: `b50` (uniform 50.01%, sensitivity 39.76%), `b25` (uniform 25.00%, sensitivity 20.03%). The apparent accuracy–budget comparison is confounded.
4. No reliable measured speedup can be claimed from these summer Phase 5 timings. Most source measurements are comparisons of estimated computation, which is not wall-clock latency.

See `docs/VERIFIED_SUMMER_AUDIT.md` for the fully specified meaning and limitations.

## Actual new MDLM inference requires a GPU and model weights

The user's ZIP contained a **134-byte Git LFS pointer**, not `model.safetensors` itself (advertised size **678,522,728 bytes**). We intentionally did not bundle it. Follow `docs/NEXT_GPU_RUN.md` and run:

```bash
python scripts/preflight_summer.py
cd external/summer-mdlm
# Activate the ORIGINAL MDLM environment, install suitable CUDA/flash-attn.
# Download model.safetensors from kuleshov-group/mdlm-owt into checkpoints/mdlm-owt/.
python -m scripts.run_phase5_budgeted --steps 100 --seeds 1 2 3
```

The last command is an **expensive historical experiment reproduction**, NOT the first command you should run. First reproduce a single 25-step original dense sample and establish parity as described in `docs/NEXT_GPU_RUN.md`; then run full experiments if resources permit.

## Continuation with Codex

Use `codex/PROMPT_FOR_INTEGRATED_V3.md` and `codex/AGENTS.md`. Codex was not invoked in this container; code was locally assembled, validated, and documented. The archive is not published to the user's GitHub account. Source remains under its original copyright/license; preserve attribution.

## Existing scaffold capabilities

Prior `src/mdlm_rethink` has a separate synthetic probe/controller pipeline (`mdlm-rethink demo`) and offline full-rollout audit (`python scripts/audit_rollouts.py ...`). **Neither is evidence of a production inference accelerator.** New `scripts/analyze_summer_evidence.py` is the real historical-evidence analysis.

## One reveal through twelve blocks

[Interactive article](site/flow.html) · [Run guide and AI collaboration audit](docs/FORWARD_TRACE_RUN.md). Serve the site using the quick start above and open /flow.html.

Commands executed from the integrated root in this workspace (temporary CPU environment with pytest, torch, numpy and matplotlib):

```bash
PYTHONPATH=src /tmp/mdlm-flow-env/bin/python -m pytest -q
nvidia-smi
cd external/summer-mdlm && python scripts/forward_information_flow.py --checkpoint checkpoints/mdlm-owt --num-examples 1 --seed 123 --mask-fraction 0.5 --patch-layers 0,5,11 --output-dir experiments/forward_information_flow
```

The first sandboxed attempt stopped at the missing project-local weights check. The subsequent GPU run used the verified Hugging Face cache and completed all 21 traces. See the updated status above.

