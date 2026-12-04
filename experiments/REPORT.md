# Follow-up: constraint ablation and overlap stress test

**Scope:** synthetic software and estimator diagnostics only. The inputs, teacher
responses and outcomes were generated. This is not a re-analysis of the paper
or a replacement for the original ablation or Figure 1.

## 1. Which constraints change the selected policy?

Each of 24 seeds used 576 flows for fitting and 1,152 separate flows for
evaluation. Within a seed each arm has the same 441 candidates, simulator,
hard assistance cap, support penalty, objective, evaluation groups and random
numbers. Each one-at-a-time ablation removes a threshold and reselects the
policy. Forward and backward pairs and an all-dropped arm are diagnostics.
Both datasets within each experiment are generated independently (different
streams); teacher IDs are local to each dataset.

Default scaling-reward weight of 0.035:

| Threshold removed | Policy changes | Removed gate fails in held-out audit | Mean Δ true discounted learning | Mean Δ valid loops / unit attention |
|---|---:|---:|---:|---:|
| TC: teacher → AI contingency | 24/24 | 24/24 | +0.00173 | −0.02140 |
| TF: teacher → AI fidelity | 0/24 | 0/24 | 0 | 0 |
| SC: student → teacher contingency | 0/24 | 0/24 | 0 | 0 |
| SF: student → teacher fidelity | 0/24 | 0/24 | 0 | 0 |
| TC + TF | 24/24 | 24/24 | +0.01126 | −0.14106 |
| SC + SF | 0/24 | 0/24 | 0 | 0 |

Differences are ablated minus full. The all-dropped result was identical to
dropping the two forward gates together. Individual null effects are local:
the remaining gates and the scaling incentive can still pick the same
policy. With the scaling weight set to zero for **all** arms, removing SF
changed the choice in 23/24 seeds and lowered valid loops per unit attention
by 0.05166. This is evidence of redundancy with the objective **in this
simulator**, not evidence that forward fidelity or backward contingency is
unnecessary. Separate stress cases should allow reacting to teacher intent
while distorting it, or preserving evidence without changing teacher decisions.

## 2. How quickly does overlap fail?

The two target policies, rewards and simulator were fixed while the behaviour
policy was progressively mixed toward a near-deterministic policy returning thin
evidence. Each setting ran on 24 independent seeds at 1,152 flows per seed,
with common random numbers across settings. Behaviour propensities are known
by construction; the nuisance Q model is fitted out of fold by teacher
group. The oracle is computed from the simulator conditional on evaluated
initial states. RMSE is over simulation seeds, not a paper estimate.

| Skew toward default logger | Target | Terminal ESS, median | Raw DR RMSE | Capped DR RMSE | FQE RMSE |
|---:|---|---:|---:|---:|---:|
| 0% | Full / unconstrained | 54.4 / 18.0 | 0.0013 / 0.0018 | 0.0012 / 0.0015 | 0.0006 / 0.0007 |
| 50% | Full / unconstrained | 4.0 / 2.2 | 0.0042 / 0.0057 | 0.0017 / 0.0019 | 0.0009 / 0.0011 |
| 85% | Full / unconstrained | 1.5 / 1.3 | 0.0314 / 0.0763 | 0.0024 / 0.0029 | 0.0017 / 0.0023 |

- For capped estimates the cumulative per-decision weight is capped at 20.
  This may trade bias for lower variance. The favourable result here depends
  on the simple, near-correct tabular nuisance model. There is no universal
  cutoff implied by this experiment.
- At **97%** skew, projecting both policies to actions with propensity at least
  0.04 raises median ESS to about **1,069** but retains only **0.7%** of the
  original target action mass (uniform average over states). Both projected
  policies collapse to the same policy. The recovered ESS therefore cannot
  support a claim about the original contrast.
- At **100%** skew, both original targets assign mass to actions never taken
  by the logger. The harness refuses the original comparison even with
  capped weights. The projected comparison is about a different policy.
- WIS, weight tails, bias, RMSE and changes in oracle value are recorded
  in the generated results. WIS may be unstable when only a few trajectories
  carry appreciable weight.

## Reproduce

From repository root:

```sh
python -m unittest -v
python -m experiments.followup --replicates 24 --out experiments/followup_results.json
```

The full JSON includes per-seed rows. Before comparing original study
policies, report target action mass retained, ESS by decision step, a weight
tail summary, and whether restricting actions changes the compared policy.
