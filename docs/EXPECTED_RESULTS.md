# Pre-experiment expectations (NOT results)

## What is already known from the summer project
- Previously revealed tokens had lower drift than newly revealed tokens (illustrative historical hidden-state drift: ~0.0029 vs ~0.3432, using the summer evaluation setup).
- Approximate reuse was plausible, but token-selection overhead prevented a convincing laptop end-to-end speedup.
- These are past preliminary observations to be independently checked; they are not produced by this repository.

## Falsifiable predictions
A. Newly revealed states are *more likely* to yield prediction flips when replaced with stale states. Could fail if affected logits have large classification margins.
B. Low previously observed logit margin predicts increased sensitivity, but confidence alone is insufficient.
C. Combining age, previous margin/entropy, step and state transition could improve the error-vs-reuse curve over a fixed periodic baseline. This is **not guaranteed**, particularly with few training sequences.
D. Actual GPU speedup can be smaller than idealized token-refresh savings or zero if output hooks and indexing add overhead.

## Example of how to interpret a real result (hypothetical, NOT forecast)
If a learned policy achieves 50% reuse with 1% unsafe probe flips on held-out cases, compare it at **matched 50% reuse** with periodic and heuristic selectors. Also inspect KL: argmax can be unchanged while probabilities drift. Do not claim '2x faster' from 50% reuse; a speedup requires direct end-to-end measurement.

## Required plots
1. Step x layer drift heatmap, split by newly revealed / unchanged.
2. Scatter/violin of hidden drift vs output KL / top-1 flip.
3. Pareto curve: unsafe reuse versus reuse fraction (separate real data from synthetic).
4. If a working kernel exists: actual latency(ms) versus independently measured generation quality.

## Feasibility
Before December 13, priority is a correct real fixed-context probe dataset and a polished public educational page. End-to-end GPU acceleration is a stretch goal for the December 22 bonus presentation.
