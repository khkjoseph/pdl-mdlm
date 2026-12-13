#!/usr/bin/env bash
set -euo pipefail
# Run only from inside the official mdlm checkout with its requirements installed.
# This uses published README args; modify for your tested summer model/config.
: "${STEPS:=25}"
: "${BATCHES:=2}"
: "${PREDICTOR:=ddpm_cache}"
python main.py \
  mode=sample_eval \
  eval.checkpoint_path=kuleshov-group/mdlm-owt \
  data=openwebtext-split \
  model.length=1024 \
  sampling.predictor="$PREDICTOR" \
  sampling.steps="$STEPS" \
  loader.eval_batch_size=1 \
  sampling.num_sample_batches="$BATCHES" \
  backbone=hf_dit
