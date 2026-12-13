# Build priorities and expected observations

## Must complete before the blog deadline (Dec 13)
- Educate a non-expert: difference between writing left-to-right and repeated blank filling.
- Make readers distinguish token identity, representation stability, and decision sensitivity.
- Show the formal prediction-flip label and why the output margin matters.
- Run grouped-split logistic risk study on at least some **real matched-context probes** when available.
- Present a plot with clear provenance and citations. Review interaction with one non-expert.

## Optional after a correct baseline
- Add a one-hidden-layer MLP controller and compare against logistic; motivation is Chapter 3 shallow-network capacity and Chapter 8 generalization, not novelty by itself.
- Compare early-vs-late residual block interventions and a gradient/Jacobian sensitivity surrogate.
- Implement genuine selective KV recomputation on an existing supported GPU backend. Time overhead with `torch.cuda.synchronize()`. May be infeasible for Dec 13.

## Ex ante expectations—not actual measurements
- Expect larger representation drift immediately after token reveal than later for most tokens (motivated by summer observations), but no guarantee that such drift implies different predictions.
- Expect a larger old logit margin to often reduce probability of a top-1 flip. Counterexamples are central to the blog.
- Expect the learned controller to recover some useful tradeoff (more reuse at a fixed small flip budget) on held-out sequences if relationships are predictive. It may tie or lose to a simple heuristic; avoid significance claims from a single split.
- The synthetic verification run generated 7,200 fake logit pairs and is NOT evidence about MDLM. Real cache speed gains cannot be forecast responsibly from those numbers.

## Target thresholds (engineering goals, NOT predictions)
- A minimum target for meaningful offline diagnostic: show nontrivial reuse (>25%) with less than 5% top-1 disagreement over all held-out token-probe rows.
- Improve on the periodic baseline at a *matched reuse fraction*; if not, report this negative result.
- A live speedup is an optional bonus and must be timed on the actual deployed implementation. A plausible result is **no speedup**, even if idealized work is saved.
