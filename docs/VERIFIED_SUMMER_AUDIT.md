# Recovered summer research: source audit (Dec 11, 2026)

## Provenance

The user directly uploaded `mdlm-optimization-mdlm_opt.zip` containing the MDLM fork, `scripts/` experimental interventions, recorded experiments, and checkpoints metadata. The SHA-256 of the original archive is recorded in `data/summer/upload_manifest.json`. The model's actual tensor weights are **not** in the ZIP. Its `model.safetensors` entry was a 134-byte Git LFS pointer advertising **678,522,728 bytes**. We did not try to run a GPU model here.

The integrated source is copied under `external/summer-mdlm/` with its license and original README, leaving the source scripts **unchanged**. Original August data files are copied under `data/summer/`. Logs and unrelated bulk output are intentionally excluded to keep the project compact. This is an archived code snapshot, not a claimed new GitHub commit.

## What was actually verified with CPU-only execution

- `data/summer/phase2b_sensitivity.csv`: **384 rows** = 8 batches × 4 stages × 12 blocks. The script replaces representations for **32 previously unmasked positions** at a single block and assesses **still-masked token predictions**. This is a local intervention; it is not a speed benchmark or full trajectory.
- Recomputed mean Phase 2B H drift by stage: early **0.0034375264**, mid-early **0.0029474040**, mid-late **0.0015167536**, late **0.0009416473**. The previous blog prints `0.0000942` for the late stage, which does not agree with its source CSV; correct this *transcription error* in the new blog.
- Mean top-1 disagreement by stage: early **1.4269%**, mid-early **1.0033%**, mid-late **0.8377%**, late **0.5767%**, for the original intervention and evaluation protocol.
- All **32 observed** final-block intervention rows (8 batches × 4 stages) had KL and top-1 disagreement of zero *on other masked positions*, despite a nonzero drift at the edited revealed positions. Source code explanation: `models/dit.py` runs the `DDiTBlock`s followed by `DDitFinalLayer` (positionwise norm, scale, linear). There is **no further attention after block 12**. Replacing representations of *revealed positions after block 12* cannot change logits of other positions. It does NOT prove the final block can be skipped: it is still needed to calculate the masked positions' states.
- `data/summer/phase5_runs.csv`: **15 runs** (five policies × three seeds). Actual fraction of *eligible optional refreshes*:
  - uniform_b50 **0.500082**, sensitivity_b50 **0.397586**: sensitivity uses **10.25 percentage points fewer** optional refreshes.
  - uniform_b25 **0.250012**, sensitivity_b25 **0.200341**: sensitivity uses **4.97 percentage points fewer** optional refreshes.
  - Consequently, nominally equal policy targets are **NOT equal realized computation budgets**; no policy superiority can be concluded from that direct comparison.
- Phase 5 logged average seconds per generated sequence: dense **24.903 s**, uniform_b50 **26.942 s**, sensitivity_b50 **27.186 s**, uniform_b25 **24.953 s**, sensitivity_b25 **24.980 s**. These are **summer records**, not a fresh benchmark; the first dense seed was much faster than the other dense seeds, so do not infer reliable relative speedups without carefully controlled GPU repeats.
- Phase 5 displayed generative PPL is a noisy sampling-quality metric. Same-seed PPL differences are descriptive and do not directly isolate the causal impact of a single stale token or block.

## Code paths and correct interpretation

| File in `external/summer-mdlm` | Scientific role | Computes less? |
|---|---|---|
| `scripts/phase2b_sensitivity.py` | Hooks **block outputs** to measure single-layer H staleness on masked predictions | **No**, diagnostic |
| `scripts/phase3b_kv_reuse.py` | Hooks computed QKV and overwrites selected cached K/V after QKV projection | **No**, diagnostic K/V approximation |
| `scripts/phase4a_selective_refresh.py` | Partitions active vs stable positions and reuses cached Transformer states | **Potentially fewer ops**, GPU speed not guaranteed |
| `scripts/phase5_budgeted_refresh.py` | Layer/stage-specific refresh schedule; logs realized optional refresh and estimated compute | **Estimated savings**, not automatically lower wall time |
| `models/dit.py` | 12 residual self-attention blocks, then positionwise output head | Explains local layer effects |

## Scientific extension: narrow and meaningful

Research question: **Can an error from a stale token representation influence other words, later layers, or subsequent denoising steps?**

1. **Spatial propagation** through bidirectional attention: at a fixed state, intervene on revealed positions and evaluate *other masked positions*.
2. **Depth dependence** through residual blocks: intervene after each block; in the last block the remaining output head has no cross-token mixing, predicting exactly zero effect on other tokens. This is a structural feature of the chosen probe, not an empirical universal law about importance.
3. **Temporal consequences** across denoising steps: needs **new GPU runs**, because Phase 2B does not measure later generations.
4. **Fair budget comparisons**: Phase 5 had unmatched realized optional refresh fractions. Fix this before claiming a risk-aware policy is superior.

## AI Collaboration Report: concrete corrections

- AI initially had only a prior blog summary and used it as if it were the full experiment. The real ZIP exposed full `Phase 2B` and `Phase 5` CSVs and code, enabling an independent numerical audit.
- **Detected**: late H drift decimal-point discrepancy. **Verified**: recomputed means directly from 384 raw rows and checked the prior stage summary CSV. **Correction**: display 0.000942 (not 0.0000942). Verify the aggregation matches intended weighting before final publication.
- **Detected**: treating "50% target budget" as "50% actual refresh" confounds Phase 5. **Correction**: show both realized fractions and mark original comparison unmatched. Future improvements require equal opportunity sets and realized compute.
- **Prevented**: mistaking the LFS text pointer for a valid checkpoint; calling the diagnostic QKV replacement a speed-up method; or claiming the zero final-block KL proves its computation can be removed.

Do not claim the blog or model has been deployed or re-executed. Do not claim a new real full-generation experiment without collecting its traces.
