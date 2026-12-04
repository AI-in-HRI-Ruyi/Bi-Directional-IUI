# Evidence boundaries: synthetic scorer verification

The earlier harness used the same `forward` parameter to control how readily
the AI followed teacher intent and how often the operation agreed with that
intent. In the backward path, `report_dist` controlled both how much the
message changed and its fidelity. The valid-loop term also rewarded complete
reporting. The earlier ablation therefore describes the fitted toy policy
family; it does not identify the standalone contribution of the four gates.

## Evidence and transport

| Stage | A trace must retain | Checks in this fixture |
|---|---|---|
| Teacher → AI | Versioned teacher instruction; goal, preferred and allowed operation, help cap, mastery criterion | Keep the teacher's reference on the action; distinguish the selected operation/autonomy from the realised action used for fidelity scoring. |
| Student → AI | Student-work trace, stated observation vs inference, inference uncertainty, goal linkage | Carry source ID with each structured claim. In real data the reference is a work event or span, not a guessed internal state. |
| AI → teacher → next action | What was shown and the observed decision linked to that report | Review preserved fields independently from teacher response. Missing teacher action means end-to-end contingency is unobserved, not zero or pass. |

In real logs, persist immutable event/report IDs, timestamps, teacher-intent
versions, observed work/span links, the actual text shown on each side and the
person's subsequent decision event. Run a blinded audit of the coding for
actual actions and report claims; these fixtures already provide the labels,
so they do not validate automatic extraction or a human rubric.

## Paired checks and examples

- **TC** compares planned operation/autonomy under the same student state:
  relevant intent change minus wording-only change. A plan can respond even if
  its delivered goal is wrong. A generic open probe can be permitted for both
  intents and still fail to respond selectively.
- **TF** checks the goal, permitted pedagogy, permitted help and criterion
  against the source intent and realised action. Boundary violation gives
  zero independently of whether the planned operation changed.
- **SC** is the weaker of the evidence → report and report → teacher-choice
  links. Use relevant changes and meaning-preserving controls, and retain both
  component results. Report/choice linkage is necessary for inspection but is
  not causal identification for observational data.
- **SF** checks content, source and claim type at the evidence → report
  boundary. A report that preserves the changing work trace but drops the
  uncertainty qualifier can still prompt a different teacher decision while
  failing the fixture fidelity threshold.

The 16 pre-specified expected pass/fail combinations all match. A separate
case suppresses evidence-to-message propagation; it records SC=0 even when
teacher choices happen to differ. Removing the teacher-response event leaves
SC unobserved even when S→M=1. Additional tests cover paraphrase sensitivity,
stale references, mislabelled observations/inferences and hard cap violations.

This deterministic exercise validates separability at the **scorer interface**.
The 0.90 gate, scores and the records are illustrative. No policy was fitted
or reranked here. Before another policy ablation, give the generator separate
controls for strategy selection and action realisation, and for report field
retention and teacher response. Then verify that the redesigned simulator
actually visits discordant profiles while keeping initial conditions, policy
capacity, optimisation budget and threshold-selection data fixed.

```sh
python -m unittest -v
python -m experiments.evidence_boundary
```
