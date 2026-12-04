# Bi-Directional IUI: synthetic verification harness

This is a new, simplified reference implementation for checking the logic of
bidirectional instructional mediation on **generated trajectories**. It is
not the original experimental code and does not reproduce the paper's
estimates. It contains no original traces, manuscripts, credentials, or
learner data.

## Run

With Python 3.10+:

```sh
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m unittest -v
python replicate.py --seed 2681 --draws 399 --out synthetic_results.json
```

## What is implemented

- A finite-state simulator with teacher intent, learner need, and a hard
  assistance cap. Actions combine a strategy and a reporting choice; autonomy
  is tied to the strategy in this simplified model. Teacher choice follows the
  returned evidence and is never set directly by the policy.
- An empirical behaviour-cloning baseline. The full and unconstrained policies
  search the same parameter grid, use the same data, hard mask and support
  penalty, and differ only in whether all four integrity thresholds are
  required. Grid search replaces the paper's alternating optimisation.
- Forward selectivity for decision-relevant changes to teacher intent;
  goal/strategy fidelity under the cap; backward contingency as the minimum
  of evidence-to-message and message-to-decision sensitivity; and structured
  evidence fidelity. Surface wording is an identity control in this simulator;
  the contrast operator is independently tested with a nonzero nuisance
  perturbation. Matching, rubric scores and thresholds are illustrative.
- Teacher-disjoint policy-training and test sets, and four teacher-group
  folds within the test set for nuisance estimation. Sequential doubly robust
  evaluation is compared with tabular fitted-Q and weighted importance
  sampling. The harness reports retained target mass by fold, weight
  quantiles, and effective sample size by step. If support is lost, the
  estimate pertains to the projected policies, not their original actions.
- Normalised, trapezoidal AUBTC on generated trajectories. Policy-specific
  AUBTC and valid loops per unit teacher attention are measured by fresh
  paired simulator rollouts with shared exogenous randomness, separately from
  off-policy estimates of discounted learning reward. An identical
  teacher → class/course → student/course resample is used in the paired
  interval; all flows of a selected participation are retained. Intervals
  hold fitted policies and nuisance models fixed.

## What a pass means

The tests check the hard boundary, each necessary threshold gate,
the distinction between evidence fidelity and actual teacher response,
known-value arithmetic, zero-support handling, overlap diagnostics,
normalised time integration, and paired resampling. The generated
benchmark has an exact learning value from the known transition kernel.
Results only validate this harness under its implemented assumptions.
For example, high retained target mass alone does not establish good
overlap: the default run has small terminal ESS for both target policies.

Reproducing the paper's empirical comparison needs the original structured
traces, outcome and mastery definitions, trained settings and scoring
annotations, group/fold identifiers and the saved propensities or materials
to refit them. Text realisation, expert rubric calibration, the original
learner-state and evidence models, and Figure 1 are outside this harness.
