# IUI synthetic ablation with separate evidence paths

## Design

The earlier policy model tied intent response to intent fidelity and tied
report transport to report fidelity. This experiment runs the separate
scorers from [the evidence boundary check](EVIDENCE_BOUNDARY.md) inside a
four-round synthetic simulator. It distinguishes strategy selection,
checking the delivered action, routing to the teacher's decision point, and
keeping evidence intact. A shared stale-report fault can block the first
backward link. Teacher uptake is a separate stochastic response to the
fresh report, affected by routing and teacher attention; the policy never
chooses the teacher's decision. The pedagogical examples are structured
fixtures, not automatically coded speech or new language-model outputs.

Each of 24 simulation repeats selected policies on 576 generated flows
and compared them on 1,152 independently generated flows. Each held-out
flow has four rounds. For each arm, we use the same 81 candidate
configurations, random draws, initial mastery, group structure and objective;
we remove exactly one score threshold and reselect. The unconstrained arm
removes all four. The primary run assumes mechanisms incur simulated
costs, and gives valid loops an objective weight of 0.03. Thresholds are
fixed before policy selection: TC 0.75, TF 0.91, SC 0.72, SF 0.94. These
thresholds and synthetic costs are not values fitted to the original study.

## Results

All 16 possible pass/fail round profiles occurred in each held-out audit.
In the primary scenario, each one-at-a-time ablation changed the selected
policy in 24/24 repeats, and the removed constraint was below its threshold
on held-out data in 24/24 repeats. The three retained constraints passed in
every corresponding held-out repeat.

| Removed gate | Held-out score for that gate, full → ablated | Other gates below threshold | Δ integrity-valid rounds |
|---|---:|---:|---:|
| TC: response to teacher intent | 0.949 → 0.350 | 0/24 | −48.7 percentage points |
| TF: fidelity to teacher intent | 0.983 → 0.783 | 0/24 | −48.6 pp |
| SC: influence on teacher decision | 0.900 → 0.406 | 0/24 | −42.3 pp |
| SF: fidelity to learner evidence | 0.978 → 0.828 | 0/24 | −48.5 pp |

An integrity-valid round here is conjunctive by definition, so the last
column is not independent evidence that any particular educational outcome
improved. The simulated immediate learning and AUBTC score can rise when
mechanisms are skipped in this intentionally costly scenario. That is a
consequence of the outcome model, not a learning claim. Paired seed-bootstrap
intervals and exact figures are in the JSON.

## When can a gate be redundant?

- Setting the valid-loop objective weight to zero did not remove the four
  gate-specific effects in the primary synthetic world.
- When all four mechanisms are cheap relative to their combined reward,
  all ablated and full policies select the same controls.
- When consequential teacher routing earns a strong task reward, removing
  SC alone leaves the outcome unchanged; TC, TF and SF still matter for the
  model's selected configuration.

The new experiment therefore separates **can be measured independently**
from **must bind in every optimisation**. Neither the old null effects nor
the present effects establish how the original classroom policy behaved.
The original empirical results still need real logged traces linking the
teacher intent version, delivered action, original student evidence, report
as shown, and observed next teacher action. This is direct simulation, not
a new off-policy evaluation.

```sh
python -m unittest -v
python -m experiments.trajectory_ablation --summary-only
# Omit --summary-only to include per-seed ablation rows.
```
