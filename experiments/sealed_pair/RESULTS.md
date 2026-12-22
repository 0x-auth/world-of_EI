# Sealed pair, probes: results

The pair is private. Only its hash is public: sha256 277e5e329f5d13efe1fd303f96ddcf79948be92325083943a7be7c678c67e44c (sealed before any run). It names one moment (the seed) and a later window of three days (the outcome), both inside one long conversation.

Code: organism/organism/probe.py (Cloudflare, ei-organism, commit c80df57), newborn. Settings were read from D1, not this repo.

## Forward: from the seed to the outcome's month (run 20261222T153756Z)
### Ran
The seed's part, scored against every part of the outcome's month two ways: the organism's map (lift, same thread allowed) and plain idf word overlap (cosine).
### Got
- 120 candidate parts. The best outcome part: map rank 19, word rank 1.
- The map's top 10: all from the seed's own conversation, on other days of that month.
- Trail (each later year's 5 strongest links to the seed): every year to the end of the conversation's export, all 5 links are in the seed's conversation, about 8 times the median strength, carried by common function words of a language that is rare in the corpus as a whole. After the export ends, the strongest links fall to about 1.5 times the median and scatter.
### Verdict
**Fail** (pass needed map rank <= 10 and map rank < word rank).

## Reverse: from the outcome to the seed's month (claims u009, run 20261222T162942Z)
### Ran
The same probe with the roles swapped. The outcome window's single-message first day is too small to form a part, so the seed is the first part of its main day (inside the sealed window, chosen before the run).
### Got
- 15 candidate parts, all in the same conversation (so conversation identity cannot help).
- The seed moment's own part: map rank 15 of 15, word rank 1. The day's other part: map rank 8, word rank 4.
### Verdict
**Fail** for the map. Plain word overlap ranks the pair first in both directions (forward 1 of 120, reverse 1 of 15).

## Design flaw, found after the forward run
The forward test did not control for conversation identity. Vocabulary is built over the whole corpus (max document frequency 0.3), so everyday words of a language used mainly in one conversation survive as rare and dominate the map. The forward probe measured "same conversation", not cause and effect. The reverse probe's candidates were all in one conversation, so it is not affected by that flaw, and the map still ranked the seed last.

## What this leaves
- The pair is linked in the record by recurring words, found from either end by plain overlap. One pair is suggestive only.
- The organism's map does not find it, with or without conversation identity in play.
- Untested: the map with the conversation's own common words removed.
