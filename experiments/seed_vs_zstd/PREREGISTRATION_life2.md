# Organism life 2: smaller step size vs counting. Pre-registration

Written 2026-12-19, after seed_vs_zstd and before any number for this run.

## Change from the plan
There is no October 2026 Claude data in D1 (the last Claude month is September). So:
- **Dev:** Sep 2026 (train Jun to Aug). It has already been seen, so it is used only to pick the step size.
- **Test:** May 2026, with train Feb, Mar and Apr 2026. This window has not been used in this series.

## Step size, picked on dev only
- Seeded organism with η ∈ {1, 0.3, 0.1, 0.03, 0.01}. Everything else is core.py as born (W = 2I, alpha 0.5).
- The η with the fewest dev bits is chosen. That η alone goes to the test.

## Test
- Same object, vocabulary rule and code length as seed_vs_zstd/PREREGISTRATION.md.
- Vocabulary is built from the Feb to Apr sessions.
- Contenders on May:
  - organism, seeded on Feb to Apr, with the chosen η
  - organism, newborn, with the chosen η
  - counting, with the same fixed parameters as before
  - plain adaptive unigram, newborn and trained (reference)

## Decision, fixed now
- **Pass:** organism (seeded, chosen η) total bits < counting total bits on May 2026.
- **Kill:** otherwise. The rule as born, with any η from this grid, does not beat counting. The next life starts its seed from counts, not from W = 2I.
- Also reported, with no verdict attached: seeded vs newborn, and organism vs unigram.
