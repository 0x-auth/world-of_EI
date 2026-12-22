# Volume test on the real record: results

Ran once, inside Cloudflare, as written in PREREGISTRATION.md (commit 5e80ad8, before any data).
Run `20261222T013106Z`; the full curve, by bin and by month, is in D1 `organism_runs.params.baseline`.

## Ran
- The whole digital-history stream the Worker ingests (messages, commits, published writing): 185,440 events, giving 157,752 scored predictions.
- A newborn organism (W = 2I, η = 1, α = 0.5), counting (λ ∈ {0.5, 0.7, 0.9}) and unigram, all predicting the same next message from the same context and all learning throughout.
- λ was picked on the first 10% of predictions: **λ = 0.7**.

## Got
Bits per prediction, organism minus counting (negative means the organism wins):

| predictions from | organism | counting (λ .7) | unigram | org − counting |
|---|---|---|---|---|
| 0 (tuning) | 8.053 | 8.077 | 8.988 | −0.025 |
| 10k (tuning) | 8.295 | 8.122 | 8.979 | +0.173 |
| 20k | 9.695 | 9.496 | 10.515 | **+0.198** |
| 30k | 10.243 | 10.187 | 10.897 | +0.055 |
| 40k | 10.655 | 10.732 | 11.092 | −0.076 |
| 50k | 10.638 | 10.836 | 11.093 | −0.198 |
| 60k | 10.652 | 10.903 | 11.138 | −0.252 |
| 70k | 10.512 | 10.825 | 11.043 | −0.313 |
| 80k | 10.580 | 10.950 | 11.175 | −0.371 |
| 90k | 10.585 | 10.961 | 11.152 | −0.376 |
| 100k | 10.611 | 10.960 | 11.132 | −0.349 |
| 110k | 10.667 | 10.976 | 11.147 | −0.309 |
| 120k | 10.811 | 11.106 | 11.284 | −0.294 |
| 130k | 10.842 | 11.251 | 11.426 | −0.410 |
| 140k | 10.752 | 11.204 | 11.386 | −0.451 |
| 150k (7,752) | 10.734 | 11.126 | 11.305 | −0.392 |

- First scored bin: **+0.198**. Last 25%: **−0.383**. Whole scored range: −0.238.
- **Verdict: pass.**
- At every λ, counting is ahead somewhere in 10k–30k, and the organism is ahead from 40k on.

## Read
- The crossing sits between 30k and 40k predictions, where the six earlier runs split (wins at ~30k+, losses at ≤8k) and near the synthetic sweep's crossing (10k–30k stationary).
- Over the last quarter the organism is 0.38 bits below counting. That's twice counting's own lead over plain frequency there (0.18).
- The 2026 "kills" (seed_vs_zstd, life 2) ran at 7k and 8k messages, below this crossing.

## Limits
- Order is `core.live` order: threads by start time. Volume and era move together, and every model gets more surprised later (8 → 11 bits), so this does not separate "more data" from "the record changed". The synthetic sweep suggests the organism's edge is partly forgetting under drift.
- One run, one stream, born settings, no seed.
- The first bin (pre-scoring) had the organism slightly ahead (−0.025), so the early disadvantage is not uniform.
- This shows the organism predicts the record better than counting at volume. It does not show that its links between threads are the cross-year links Space is after. That needs the sealed-links test.
