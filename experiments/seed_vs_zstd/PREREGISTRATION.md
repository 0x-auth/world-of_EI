# Does the organism's seed know Space? Pre-registration

Written 2026-12-19, before any test-month numbers were computed.

## Question
Take a month the organism has never seen. Store its messages as the organism's prediction plus the residue (what the prediction got wrong). Is that smaller than what a general compressor needs, when that compressor is also given the earlier months?

## Data
- digital-history D1, source `claude`, every role.
- Train: messages dated 2026-06, 2026-07 and 2026-08.
- Test: messages dated 2026-09.
- Threads are split into sessions at 6 h gaps and messages are cut to 4000 chars, as the Cloudflare run does.
- The Cloudflare seed has already seen 2026-09, so it is not used here. Every organism in this test is born fresh.

## Object being stored
- Vocabulary: `build_vocab` on the train sessions only (size 4000, min_df 3, max_df 0.3).
- Each message becomes S, its set of in-vocabulary `tokens()`. Messages with an empty S are skipped for every contender.
- Test messages are taken session by session in start order, and in time order within a session.

## Contenders
1. **zstd+dict.** The test stream is written as one line per message (S sorted, joined by spaces) with a blank line between sessions. zstd level 19 uses a 110 KB dictionary trained on the train stream written the same way. Plain zstd -19 is reported for reference.
2. **counting.** Online counts carried over from the train months.
   - p(w) = 0.5·Puni(w) + 0.5·Pco(w)
   - Puni = (U[w] + 0.5) / (ΣU + 0.5V)
   - Pco = Σ_c ctx[c]·(C[c,w] + 0.1) / (C[c,·] + 0.1V)
   - ctx is the organism's own decayed context (alpha 0.5). With no context, only Puni is used.
   - Counts are updated after each message is coded.
3. **organism (seeded).** core.py's rule as it stands: softmax(b + Wᵀc), dW = η·c(y−p)ᵀ, η = 1, born W = 2I. It lives the train months forward, then keeps learning through the test month. p is read before each update. With no context it uses softmax(b).
4. **organism (newborn).** Same rule, test month only. Reported for reference.

## Code length for the model contenders
For each message: Σ_{w∈S} −log2 p(w) − log2(|S|!) + Elias-gamma(|S|) bits. The result is ideal arithmetic-coding length, so it is a fair stand-in for a real encoder, within a few bytes overall.

## Decision, fixed now
- **Primary.** If organism (seeded) total bits < zstd+dict total bits on the test month, the seed knows something about Space that a general compressor given the same past does not. Otherwise this is a kill: in this setup the seed does not beat the general method.
- **Secondary.** Organism (seeded) vs counting. If counting wins, counting is the floor and the organism needs a richer seed.
- No parameter is tuned on the test month. The numbers above are the only run.
