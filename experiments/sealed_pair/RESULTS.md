# Sealed pair, forward probe: results

The pair is private. Only its hash is public: sha256 277e5e329f5d13efe1fd303f96ddcf79948be92325083943a7be7c678c67e44c (sealed before any run). It names one moment (the seed) and a later window of three days (the outcome), both inside one long conversation.

Run 20261222T153756Z, in Cloudflare (ei-organism, commit c80df57), newborn, organism/organism/probe.py. Settings were read from D1, not this repo.

## Ran
The seed's part, scored against every part of the outcome's month two ways: the organism's map (lift, same thread allowed) and plain idf word overlap (cosine).

## Got
- 120 candidate parts. The best outcome part: map rank 19, word rank 1.
- The map's top 10: all from the seed's own conversation, on other days of that month.
- Trail (each later year's 5 strongest links to the seed): every year to the end of the conversation's export, all 5 links are in the seed's conversation, about 8 times the median strength, carried by common function words of a language that is rare in the corpus as a whole. After the export ends, the strongest links fall to about 1.5 times the median and scatter.

## Verdict
**Fail** (pass needed map rank <= 10 and map rank < word rank).

## Design flaw, found after the run
The test did not control for conversation identity. Vocabulary is built over the whole corpus (max document frequency 0.3), so everyday words of a language used mainly in one conversation survive as rare and dominate the map. The probe measured "same conversation", not cause and effect. The pre-registered reverse probe (claims u009) has the same flaw and runs as registered; a fixed version (candidates within the conversation only, its own common words removed) follows.
