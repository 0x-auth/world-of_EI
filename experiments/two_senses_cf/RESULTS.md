# Two senses: results

Ran once, inside Cloudflare, as written in PREREGISTRATION.md (commit 99e568c). Run `20261222T032808Z`; the curve is in D1 `organism_runs.params.baseline`.

## Ran
The whole stream (157,752 scored predictions). On the same predictions: the newborn organism, and the same organism with a second sense, a decayed trace of what surprised it (G born 0).

## Got
Two senses minus organism, bits per prediction (negative means two senses wins):

| from | organism | two senses | diff |
|---|---|---|---|
| 0 | 8.053 | 8.048 | −0.0045 |
| 10k | 8.295 | 8.286 | −0.0087 |
| 20k | 9.695 | 9.672 | −0.0230 |
| 30k | 10.243 | 10.222 | −0.0207 |
| 40k | 10.655 | 10.649 | −0.0067 |
| 60k | 10.652 | 10.642 | −0.0098 |
| 90k | 10.585 | 10.578 | −0.0077 |
| 120k | 10.811 | 10.802 | −0.0097 |
| 150k | 10.734 | 10.725 | −0.0090 |

(Every bin is in the D1 curve; all 16 are negative.)

- Scored range: **−0.0102**. Last quarter: **−0.0090**. **Verdict: pass.**
- The organism's own numbers are identical to volume_cf (bits_first 8.052751 in both runs, retro 9.230638), so the run is deterministic and complete.

## Read
- Watching its own surprise helps, in every stretch of the record, but by about 0.1% of the bits. The organism's lead over counting at the same point is about 40 times larger.
- The gain is largest at 20k to 30k (−0.02), the stretch where the organism is still behind counting. Surprise memory helps most while the map is still thin.
- This form is the simplest one: one linear channel, G born 0. It shows the sense carries information. It does not yet show a drive (weighting which errors matter), which is what follow_errors.py did and what boilerplate needs.

## Also settled here (bridge n=23, n=24)
- The 1.18-bit gap between life 1 (9.237) and these runs (8.053) is a measurement difference: core.live averages the first 2,000 predictions, the baseline reports its first 10,000-prediction bin. Strikes act on the link matrix after living and never touch prediction; retro_first is 9.230638 with 0 and with 129 strikes.
- Exit 137 after each run is `container.destroy()` at the end of collect, after the row is written.
