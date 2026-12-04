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
