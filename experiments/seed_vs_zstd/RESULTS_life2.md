# Organism life 2: results

Ran once, as written in PREREGISTRATION_life2.md (committed in 7d55f66 before any number).

## Dev, used only to pick η (Sep 2026, train Jun to Aug)

| η | 1 | 0.3 | 0.1 | 0.03 | 0.01 |
|---|---|---|---|---|---|
| bits/msg | **202.107** | 204.668 | 207.776 | 210.568 | 211.758 |

Chosen: η = 1. A smaller step is worse, so the guess that η = 1 overshoots was wrong.

## Test (May 2026, train Feb to Apr; 8,207 train and 3,336 test messages)

| contender | bits/msg |
|---|---|
| **counting** | **161.47** |
| unigram, newborn | 163.96 |
| unigram, trained | 165.62 |
| organism, seeded | 166.39 |
| organism, newborn | 168.14 |

## Verdict: kill
Counting is 3.0% smaller than the seeded organism. The rule as born does not beat counting with any η from the grid.

## Same pattern as Sep
- Counting < plain frequency < organism.
- The seed saves about 1% over newborn, in both months.
- The organism's learning from context loses to ignoring context altogether.

## Next (fixed by the pre-registration)
The next life starts its seed from counts, not from W = 2I.
