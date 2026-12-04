# Forward 2×2 and experiment overview

The overview figure separates the two evidence paths and three research
comparisons. It is a proposed method map, not a report of new classroom
experiments. The four-gate ablation and off-policy diagnostics are reported
separately in this directory.

The forward design independently changes whether the planned operation
responds to the teacher's changed intent (TC) and whether the delivered
action preserves it (TF). The same generated student cases, student-state
truth, teacher fallback, report-routing rule, random inputs and assessment
items are used for all four cells. The backward mechanism is fixed; evidence
quality can still differ as a result of the forward manipulation.
The next-action accuracy compares the synthetic teacher decision against
the generated learner need. Delayed simulated mastery uses a separate
24-item response draw, compared with the initial mastery probability; this
is an illustrative measurement process, not a real follow-up assessment.

Resample teachers, then classes, then student participations, keeping all
three flows per sampled participation. Within each bootstrap draw, reuse
the identical indices for every cell. The top panels show marginal
intervals around cell means; the lower panels give paired intervals for
HC−LC within fidelity level and the difference of those differences.

The main plot is a positive control with a deliberately planted interaction
in the work-signal accuracy equation. The additive negative control omits
that term and is recorded in the JSON. These are design and estimator
checks only: magnitudes and signs here are not classroom effect estimates
and cannot replace the original experimental figure.

```sh
python -m pip install -r requirements.txt matplotlib
python -m unittest -q
python -m experiments.forward_factorial
```
