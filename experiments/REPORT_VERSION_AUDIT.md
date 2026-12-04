# Report version and wording check

The initial synthetic scorer linked decisions to IDs derived from student
observation IDs. That works in fixtures with one report per observation,
but cannot distinguish two revisions. This additive audit keeps separate
IDs for the observation, each immutable report and each presentation.
It checks the latest report presentation before a choice for the same
teacher, session and observation. A generated but unseen revision does
not replace a shown one. For settings where teachers can deliberately
compare older reports, define and log the focused version instead of
using a latest-display rule.

The audit additionally compares teacher actions under a real evidence
change with those under a meaning-preserving paraphrase. It records whether
the wording-only choice remained stable, and does not credit a change driven
by wording. If either decision is missing, the matched contrast is
unobserved. Tests cover a stale displayed revision, a generated but unseen
revision, a future presentation, wording-only sensitivity and missing data.

This audit does not change the previously reported simulations. Original
classroom logs still need presentation and decision events to support
empirical evaluation.
