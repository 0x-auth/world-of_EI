# seed_vs_zstd: results

The test ran once, exactly as written in PREREGISTRATION.md (committed in ec6ffb6 before any data was pulled).

- Train: Jun to Aug 2026, Claude source, 252 sessions, 7,036 messages.
- Test: Sep 2026, 113 sessions, 3,643 messages.
- Vocabulary: 4000 words.
- The organism used here matches core.Organism.step to within 2.4e-7 on random inputs.

| contender | total bits | bits per message |
|---|---|---|
| zstd -19 + 110 KB dict | 1,493,904 | 410.08 |
| zstd -19 plain | 1,487,224 | 408.24 |
| counting | 713,866 | **195.96** |
| organism, seeded on Jun to Aug | 736,276 | 202.11 |
| organism, newborn | 743,595 | 204.12 |

## Pre-registered verdicts
- **Primary (organism seeded < zstd+dict): passes.**
- **Secondary (organism seeded < counting): fails.** Counting is 3.0% smaller.

## The primary was a weak test
zstd has to spell out every word, and it cannot use the fact that each message is a set. The newborn organism, with no past at all, also beats zstd by 2x. So the pass comes from coding by token, not from the seed. This flaw is in the pre-registration itself and the result is reported as it came out.

## Exploratory (not pre-registered)
A plain adaptive unigram, with no context and no seed:

| contender | bits per message |
|---|---|
| unigram, newborn | 198.88 |
| unigram, trained on Jun to Aug | 200.93 |

Both organisms lose to word frequency alone.

## Read
- Holds in what was tested: one month, one source, the organism's born parameters (η = 1, W = 2I).
- What the organism learns from context costs it more than it gains.
- Carrying the seed saves 1.0% over newborn (202.11 vs 204.12).
- Counting is the only contender that beats plain frequency (by 1.5%).
- For this source and month, counting is the floor.
