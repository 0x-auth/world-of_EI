# Volume test on the real record, run inside Cloudflare. Pre-registration

Written 2026-12-22, before the code below has seen any of Space's data.

## Why
Across six past runs on Space's text, the error-driven organism beat counting only when it had lived through about 30k messages or more (organism v0, convorg chat), and lost at 8k or fewer (seed_vs_zstd, life 2, convorg email). A synthetic sweep (meta.py, 22 Dec) reproduced a single crossing between 10k and 30k. Those runs differed in more than volume. This test holds everything fixed and lets volume grow.

## Data
Everything the ei-organism Worker already ingests from D1 `digital-history`: messages (all sources), commits, published writing. Same cleaning, the same 6-hour session split, the same 4000-term vocabulary (`core.build_vocab`, unchanged). Order: `core.live` order, threads by start time, messages in order within a thread.

## Contenders, scored on every prediction the organism makes, the same context
- **organism**: `core.Organism`, unchanged, **newborn** (W = 2I, no carried seed), η = 1, α = 0.5.
- **counting**: p = λ · (c · S) / Σ + (1 − λ) · u, where S[i, j] is the sum of c_i over every following message that contained j, and u is add-0.5 term counts. Both keep counting through the whole life (predict first, then count). λ ∈ {0.5, 0.7, 0.9}.
- **unigram**: u alone.
- Score: `Organism.step`'s own bits, the mean −log₂ p over the next message's terms.

## Picking λ
The λ with the fewest bits over the **first 10%** of predictions is chosen. Only the remaining 90% is used for the verdict.

## Measure
Organism minus counting, bits per prediction, in consecutive bins of 10,000 predictions.

## Prediction
The gap is positive in the first scored bin and negative over the last 25% of predictions.

## Verdict
- **Pass:** the first scored bin is > 0, and the last 25% is < 0.
- **Kill (volume does not carry over to his record):** the last 25% is ≥ 0.
- **Not a crossing:** the gap is < 0 from the first bin. The organism already beats counting at small volume here, so the 2026 losses came from something other than volume.

## What this run changes
- A request whose value starts with `baseline` runs a newborn life with the baselines. Its seed is kept under its run id and does **not** replace `seed/latest.npz`, so life 2's seed stays the one carried forward.
- Links are still computed and written as for any life.
