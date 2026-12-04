# Synthetic layout preview: preserve interaction, then check scale

This figure previews a main results comparison, using only synthetic data.
Both arms select from the same candidate policies and evaluate on the same
1,152 simulated flows. The full arm must satisfy all four thresholds; the
unconstrained joint arm can ignore these four thresholds. Both have the
same model capacity and objective; only the gate constraints differ.

Panel A shows each integrity score and its own gate. Plot the four scores
separately; a passing score cannot offset a failing score in another row.
Panel B shows full minus unconstrained for three different quantities:
valid completed loops per 10 units of teacher-attention time, discounted
learning value, and the normalised area under the goal-aligned mastery
curve (AUBTC). The 10-minute scaling denominator and time window are
generated for the preview. The synthetic cost model favours immediate
learning when a verification/delegation step is skipped. Neither this
direction nor the magnitude should be read as a classroom result.

The ratio of valid loops to attention is estimated as total loops divided
by total attention, recomputed in each paired draw. Both arms share the
draw at the teacher, class, and student-participation levels. The shaded/
line intervals reflect simulation sampling, not uncertainty about the
original classroom effects or unobserved mechanisms.

```sh
python -m pip install -r requirements.txt matplotlib
python -m experiments.bidirectional_preview
```
