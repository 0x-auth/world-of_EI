# Two senses: does the organism gain from watching its own surprise? Pre-registration

Written 2026-12-22, before the code below has run on any of Space's data.

## Why
Every reader of Space's that worked learned from where the error keeps returning, not from similarity:
- `follow_errors.py` (OCR with no alphabet): similarity alone reads 52% of the letters. A second level that watches only the error finds the hidden pixels and reads 97%.
- error-of organism B learns only from A's refutations and needs 1 check per goal where A needed many.

The organism uses each error once, to update W, then forgets which terms surprised it. This test gives it a second sense: a decayed trace of what surprised it.

## Contenders, same stream, same predictions as volume_cf
- **organism**: unchanged, newborn, the same run as volume_cf (W = 2I, η = 1, α = 0.5).
- **two senses**: z = b + Wᵀc + Gᵀs.
  - c is the usual context of what was said.
  - s is the surprise trace: after each message, s ← α s + (1 − α) u, L1-normalised, where u_w = −log₂ p_w for each term w of the message (what it failed to expect, weighted by how much), normalised to sum 1.
  - W born 2I, G born 0 (it does not know at birth what surprise means). One softmax. Both learn from the same error: ΔW = η c (y − p)ᵀ, ΔG = η s (y − p)ᵀ, Δb = η (y − p).
  - s resets with c at the start of each thread.
- counting (λ picked as in volume_cf) is reported for reference.

## Measure
Two senses minus organism, in bits per prediction, over predictions after the first 10% (the same scored range as volume_cf).

## Verdict
- **Pass:** two senses < organism over the scored range, and over the last 25%.
- **Kill:** either is ≥ 0. Watching its own surprise, in this form, adds nothing.

## What it does not test
Whether the links change. Only prediction is scored.
