# Two senses, control: results

Run 20261222T142807Z, in Cloudflare (ei-organism, commit a9f69a6), newborn, 157,752 predictions, same stream as two_senses_cf.

## Ran
Two senses (second channel weighted by surprise, −log₂ p) against two uniform (the same second channel, each term weighted 1/|message|), as pre-registered.

## Got
| measure | two senses − two uniform |
|---|---|
| scored (after the first 10%) | +0.00198 bits |
| last 25% | +0.00132 bits |

Two senses against the organism alone, same run: −0.01021 scored, −0.00902 last quarter (pass, as in two_senses_cf). The run is deterministic: the organism and the volume gaps match two_senses_cf exactly.

## Verdict
**Kill.** Both gaps are ≥ 0. The gain of two senses comes from having a second learning channel, not from what the surprise trace carries. Weighted by surprise, the channel does slightly worse than with equal weights.

## What this leaves
- Still holds: a second channel with its own trace helps (−0.010 bits).
- Not supported here: that the organism's own surprise is what helps.
- Untested: surprise weighted by recurrence (as in follow_errors.py, the error that comes back), and surprise with slow decay.
