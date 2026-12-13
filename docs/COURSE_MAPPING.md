# Course concept → why it matters to this research

Each item distinguishes material in the POSTECH PDL lectures from the proposed extension.

1. **Transformers (Lecture 12, pages on causal masking and KV cache):** Autoregressive hidden states for an unchanged causal prefix remain valid. Bidirectional MDLM predictions can depend on both sides, so revealing a token can invalidate earlier states. **Extension:** controlled stale-state interventions.
2. **Diffusion models (Lecture 13, 'Diffusion for language', beyond-the-textbook page 50):** Masked token corruption, reverse unmasking using bidirectional Transformer, weighted masked-token cross entropy. **Extension:** why its iterative compute invites reuse.
3. **Loss functions (Lecture 5, maximum likelihood and categorical cross entropy):** Probability distributions, not only hard answers. **Extension:** compare full vs stale softmax via KL, plus top-1 flips. A flip is not equivalent to KL.
4. **Supervised learning (Lecture 2):** Inputs, labels, learned predictor. **Extension:** train tiny classifier to estimate cache-reuse risk from already-known features (age, past confidence).
5. **Measuring performance (Lecture 8, 'Choosing hyperparameters' and 'test set assumption'):** validation for choosing hyperparameters, untouched test set for estimating generalization. **Extension:** split by original sequence, avoid repeated-denoising-step leakage and report uncertainty.
6. **Residual networks (Lecture 11, 'Learn the change, not the map' and 'A highway for the gradient'):** identity plus learned residual functions changes signals across depth. **Extension:** investigate whether a small hidden perturbation changes output logits; residual paths alone do not guarantee stability or instability.
7. **Fitting models (Lecture 6) + gradients/initialization (Lecture 7):** optimizer, learning rate and derivatives. **Extension:** logistic controller fits a cost-sensitive binary target; optional gradient/JVP sensitivity is strictly a stretch objective.
8. **Regularization:** included in syllabus but full lecture file not supplied; do not attribute a specific method to uploaded lecture notes. **Extension:** L2 on controller mitigates overfitting; test experimentally.

## What not to add without purpose
Do NOT append GAN, VAE, flow-matching, CNN and GNN sections solely to name more topics. Their direct conceptual benefit to this token-refresh question is currently weaker than supervised learning, uncertainty, generalization and residual dynamics. Cover those only if a concrete experiment requires them.
