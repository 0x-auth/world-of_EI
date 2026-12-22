# Two senses, control: is it the surprise, or just a second channel? Pre-registration

Written 2026-12-22 evening, after two_senses_cf (pass, −0.010 bits, 16/16 bins) and bridge turns n=28 to n=31, before this code has run on Space's data.

## Why
Two senses adds a second matrix G that learns from a trace s. Its gain could come from what s carries (surprise), or only from having a second learning channel (more capacity, a second step on the same error). The bridge proposed shuffled, shifted and phase-randomized surprise as controls, all aimed at slow decay. In the run, s decays fast (α = 0.5 per message, entries below 1e-3 dropped, reset at every thread), so the sharper control is to keep everything and remove only the surprise.

## Contenders, same stream, same predictions
- **two senses**: unchanged from two_senses_cf.
- **two uniform**: identical in every way (W born 2I, G born 0, one softmax, same error, same decay, same reset), except the trace weights each term of a message equally (1/|message|) instead of by −log₂ p.

## Measure
Two senses minus two uniform, bits per prediction, over predictions after the first 10% and over the last 25%.

## Verdict
- **Pass (the surprise carries it):** both are < 0.
- **Kill (it was the second channel):** either is ≥ 0.
