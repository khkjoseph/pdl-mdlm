# Required real-model export: `real_cases.jsonl`

One JSON object per **fixed-context stale intervention / affected target-token comparison**:
```
{"sequence_id":"val_document_0001","step":7,"token_id":45,
 "age":2,"unmask_age":1,"newly_revealed":0,
 "last_margin":0.23,"last_entropy":2.12,
 "step_fraction":0.28,"layer_fraction":0.50,
 "dense_logits":[0.3,1.5,-0.4],"stale_logits":[0.2,1.3,-0.2]}
```

Use the same vocabulary index ordering, timestep, input token IDs, and context for both arrays. Previous entropy/margin must be available BEFORE making the current refresh choice. Inference cache must come from the immediately preceding sample state (or explicitly record its age).

**Data collection method (existing summer code required):**
1. Run a predetermined denoising trajectory and save the step-t input tokens and noise/time embeddings.
2. At t-1, record block outputs/KV for relevant token positions.
3. At t, run a full forward pass on the frozen step-t input; capture dense logits.
4. At **the same t and same input**, rerun with a forward hook replacing the selected block outputs (or integrate stale KV in the summer implementation); capture stale logits. `src/mdlm_rethink/torch_hooks.py` supplies a generic output-state replacement hook only; you must identify the correct model block and tensor shape.
5. Compare prediction distributions at target masked positions whose decisions could be affected. Store one row for each affected output and include the intervention metadata in separate fields when desired.
6. Group cases by *sequence_id*, not by token, in train/validation/test.

**Warning:** A hidden-state substitution at an intermediate block is not equal to a production KV-cache optimization. Label exact intervention type (e.g. `hidden_state_block_output`) and do not extrapolate a speedup. If the official model's backbone does not expose a suitable block or the summer code cannot be recovered, avoid inventing real measurements.

When collecting a distribution over 50k vocabulary items, disk output can be large. First sample a limited number of target positions/steps/sequences, or save a shared vocabulary-index subset that includes BOTH models' top candidates; a truncated distribution must not be labeled exact KL. For exact KL, retain full logits, probabilities or an appropriate streaming calculation.
