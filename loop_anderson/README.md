# Anderson acceleration of looped-transformer inference — proof-of-concept scripts

Question: can Anderson acceleration (window-3) cut the number of loop iterations a
*loop-trained* transformer needs at inference, measured as accuracy per iteration budget?

## Files
- `train.py` — tiny looped transformer (2-layer shared block, input injection each step,
  Geiping-style randomized loop counts 1-16, truncated BPTT through last 4 loops) trained
  on directed-graph reachability (16 nodes, 18 edges, balanced labels). ~15-30 min on CPU.
- `eval_anderson.py` — runs the frozen model two ways on the same test set: vanilla
  iteration h_{k+1} = f(h_k) vs Anderson acceleration on the same map (per-sample
  regularized least squares, window m=3), reporting accuracy and relative residual at
  every iteration budget 1-16.
- `results.json` — results from run 1 (12-node graphs, unbalanced labels).

## What happened on a 4-core CPU box (Dec 4, 2026)
1. Run 1 (12 nodes, unbalanced): model reached 75% but accuracy was FLAT across loop
   counts — it solved the task in one pass, so there was nothing to accelerate. Anderson
   on this non-converging map actively hurt (75% -> 62%) and slowed residual decay.
2. Run 2 (16 nodes, balanced labels): underfit (~60%), accuracy still ~flat in loop count.
3. Run 3 (wider, lr 1e-3): collapsed to chance.

Conclusion so far: the test is only meaningful on a model whose accuracy genuinely grows
with loop count. CPU-scale training here did not produce one. The scripts transfer
directly to a real looped model: replace `LoopedTransformer.step/embed/readout` with your
model's loop step and readout, and run `eval_anderson.py`.

## Relevant prior work (checked Dec 4, 2026)
- Training-Free Looped Transformers (arXiv:2605.23872): tried Anderson/Aitken/heavy-ball
  on frozen non-looped LLMs; Anderson is in their failed-configurations list; they chose
  a Runge-Kutta scheme instead.
- Solve the Loop (arXiv:2605.12466): Anderson inside an equilibrium-trained model;
  marginal gains over their learned warm start.
- Two-Scale Latent Dynamics (arXiv:2509.23314): second-difference stopping rule, no
  acceleration of iterates.
Open: Anderson on a model *trained as looped* (convergent iteration), measuring
iterations-to-quality; separating solver gains from warm-start gains.

## Review note (Dec 8, 2026): this question was already measured on real looped models
- **Run 1's 75% is likely the majority-class rate.** With unbalanced labels most pairs are "not reachable", and
  the exact, flat 0.75 at every loop count suggests the model always answered "no". The balanced run 2 (~60%)
  fits that. So no run had a working model to accelerate.
- **`results.json` cannot be reproduced from this folder**: it is from run 1 (12 nodes), the code is now set to
  16 nodes, and `model.pt` is not committed.
- **The Anderson code looks correct** (the standard form, same as in the Looped-Transformer repo).
- **The "open" question above was already tested** in the Looped-Transformer repo (`docs/experiment_report.md`,
  Sec. 4.13, Nov 6, 2026, `run_fixed_point*.sh`), on models trained at random depth:
  - **Parcae-140m / 1.3b:** Anderson helps a little (at K = 8 loops it matches plain K = 16 in perplexity). But on
    1.3b it **stalls** at a nearby non-fixed point: KL to a 64-loop teacher 0.050 at K = 16 and 0.047 at K = 32,
    while plain looping reaches 0.037 at K = 32. Plain finish, memory restarts and a larger memory did not fix it.
  - **Huginn-3.5B:** Anderson is **worse than plain looping at every K**. Huginn has 20+ slow, rotating directions
    (|λ| about 0.9–1), which a memory of 2–5 past states cannot model.
  - Verdict there: **no go**. The solver only helps where plain looping already works well.
- **Recommendation:** no GPU time for this folder. A new attempt would need a reason to expect a different result
  than Sec. 4.13: for example a model with only a few slow directions, measured by distance to the true fixed
  point (not perplexity), separating solver gains from warm-start gains.
