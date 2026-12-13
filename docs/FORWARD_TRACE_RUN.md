# Follow one reveal

Open [the interactive article](../site/flow.html) via `python -m http.server 8000 --directory site` from the integrated root, then visit http://localhost:8000/flow.html. The first diagram is conceptual. The measured section needs a successful export. Direct file viewing may block fetch.

## Standard GPU procedure for full wrapped examples

Use the archived fork's compatible CUDA environment including Lightning, Hydra, datasets, Transformers, FlashAttention and matplotlib. Use one BF16-capable GPU and trusted local checkpoint code. Keep the supplied config and Python files. From the integrated root run the following commands. The download is roughly 679 MB.

```bash
cd external/summer-mdlm
curl -fL https://huggingface.co/kuleshov-group/mdlm-owt/resolve/d0958fa851335ece6c15260ce0025f030673c0fb/model.safetensors -o checkpoints/mdlm-owt/model.safetensors
export CUDA_VISIBLE_DEVICES=0
python scripts/forward_information_flow.py --checkpoint checkpoints/mdlm-owt --num-examples 1 --seed 123 --mask-fraction 0.5 --patch-layers 0,5,11 --output-dir experiments/forward_information_flow
python scripts/forward_information_flow.py --checkpoint checkpoints/mdlm-owt --num-examples 3 --seed 123 --mask-fraction 0.5 --patch-layers 0,5,11 --output-dir ../../results/forward_information_flow
cd ../..
python scripts/export_forward_trace_to_site.py results/forward_information_flow
```

Append `--cache-dir /path/to/cache` to use a prepared openwebtext-valid_validation_bs1024_wrapped.dat directory under that cache. The default is data inside the fork. Without a cache the original loader can download and preprocess a large corpus. GPT-2 tokenizer files also need to be accessible. Use a new output folder per completed run. Each masked_log_probs_*.pt holds both normalized distributions on remaining masks only (about 206 MB per default example). Keep raw validation IDs and prediction files local. Review text fragments before publishing the browser subset.

## Reading the output

The entry point composes the fork's config and calls main._load_from_checkpoint and dataloader.get_dataloaders with skip_train. No training, EMA swap or sampling occurs. One randomly ordered validation sequence at a time, full length 1024. Valid positions include boundary tokens. Mask exactly round(fraction × length), reveal the first shuffled position from ground truth. The default leaves 511 masks per example. The input sigma is approximately ln 2, independent of mask fraction. The wrapper and checkpoint disable time conditioning.

* metadata.json records configuration, provenance and selection. summary.json includes prediction IDs, per-target KL, counts and control errors. KL uses normalized float32 log probabilities in nats. Values below −0.000002 abort, tiny negative roundoff becomes zero. Both zero vectors have cosine distance zero, exactly one zero vector has distance one.
* trace_rows.csv lists every position. Layer 0 input is the embedding. The norm2 input includes the gated attention addition. Block output includes the gated MLP addition. The two plots show a source-centered window and two token trajectories. Values compare contexts at the same boundary, not elapsed time or individual update norms.
* patch_rows.csv reports changed argmax counts out of n_masked_eval and mean KL on the same current input. The chart averages example means. CLI and CSV use 0–11. Charts use 1–12. The last block is always included. A failed control aborts before summary creation. No output head mixing is expected after block 12.
* The site displays up to 17 nearby tokens plus the nearest remaining mask if outside that window. Read a row horizontally through depth or select any cell to compare all three residual boundaries. The prediction panel separates the reveal contrast from the same-input patch. No attention weights or speed measurements are inferred.

## AI Collaboration audit

The first candidate was the default validation loader. Inspection of configs/data/openwebtext.yaml showed valid=wikitext103. configs/data/openwebtext-split.yaml and dataloader.py instead select the final 100,000 OpenWebText training documents as validation. The runner explicitly chooses that split.

A hook on attn_out would omit the gate and residual. Both models/dit.py and checkpoints/mdlm-owt/modeling_mdlm.py feed the gated sum into norm2. The runner uses its pre-hook. The CPU test independently calculates both toy residual sums. It cannot establish GPU numerical behavior.

Phase 2B passes distinct sigma values. diffusion.py squeezes the last dimension and zeros sigma when conditioning is disabled. The new paired runs share one [1,1] tensor and verify the effective value. The final-layer positionwise head motivates an explicit negative control. The historical zero result is separate evidence.


## Completed GPU sweep, December 12

[Measured results](../results/forward_information_flow/variable_length/README.md). Commands run from the integrated root follow. Use a fresh output directory for another run. The cache paths identify the checkpoint revision and prepared OpenWebText dataset. The temporary Python environment was used only for comparison and CPU tests.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1; export PATH="$HOME/miniconda3/envs/mdlm/bin:$PATH"; (cd external/summer-mdlm && python -u scripts/forward_information_flow.py --checkpoint ~/.cache/huggingface/hub/models--kuleshov-group--mdlm-owt/snapshots/d0958fa851335ece6c15260ce0025f030673c0fb --owt-cache ~/.cache/huggingface/datasets/openwebtext/plain_text/0.0.0/79d93d786212f7344586290adb811d4ae6a1762c --lengths 16,32,64,128,256,512,1024 --num-examples 3 --output-dir ../../results/forward_information_flow/variable_length)
/tmp/mdlm-flow-env/bin/python scripts/compare_forward_lengths.py results/forward_information_flow/variable_length
PYTHONPATH=src /tmp/mdlm-flow-env/bin/python -m pytest -q
```

Use --lengths with an increasing comma-separated list through 1024. Each length needs at least two initial masks. Keep the same list when reproducing a sweep since mask draws are per suffix. Without --owt-cache the fork's standard validation loader supplies wrapped sequences. The comparison script checks controls and shared targets before writing the comparison files and site JSON. Open /flow.html over HTTP to change lengths.

Audit correction. The initial project-local weight check and sandboxed NVML query missed the cached model and GPU. The cached SHA-256 matched the expected digest, and the existing MDLM environment detected CUDA outside the sandbox. The Arrow metadata identifies the builder as parquet and the dataset as openwebtext. The corrected check uses dataset_name. All 21 GPU traces completed and all 16 CPU tests passed.
