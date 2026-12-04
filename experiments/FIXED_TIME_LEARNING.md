# Compare learning and teacher attention at fixed instructional time

This sensitivity run keeps the two illustrative policy configurations from
the prior bidirectional preview fixed. The configurations are **not**
retrained against the new outcome. For each of 1,152 matched flows, both
configurations spend four five-minute instructional rounds. They use shared
random draws, starting mastery and 32 delayed assessment draws.

The old toy outcome subtracted intervention costs from each mastery increment.
The new trajectory leaves that decrement out: mastery depends on simulated
task practice and whether the next instructional action fits the learner's
need. Teacher attention is recorded independently in minutes. The script
tests that doubling those attention minutes does not change any learning
output when the action is unchanged.

The three separate generative scenarios set the effect of taking up a
report on decision accuracy to +0.20, zero, or −0.20, relative to a
0.60 fallback probability. Lower evidence quality or poor application may
in principle make an action worse despite a formally intact loop. Changing
this probability difference leaves evidence-gate scores, attention and
valid-loop capacity fixed by design. This is a sensitivity exercise, not a
finding about those classroom probabilities. Exact equality in the null
comes from the shared inputs and identical learning mechanism.

Discounted learning is the sum of four mastery increments discounted at
0.95. Delayed gain is simulated post-test minus baseline assessment, using
matched item draws as a common-random-number device. AUBTC integrates
goal-aligned mastery against the same normalised 20-minute timeline in
both arms. Effective capacity is total valid and on-time loops divided
by total teacher attention, per ten attention minutes. Resample teachers,
classes and participations jointly across arms for paired 95% intervals.
These intervals condition on the stipulated simulator and frozen policies.

```sh
python -m pip install -r requirements.txt matplotlib
python -m unittest -q
python -m experiments.fixed_time_learning
```
