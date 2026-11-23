# 0027 — Hold length cannot key the command grammar

Date: 2026-11-22

Data: the seven October phone sessions in `emg-tds/scripts/demo_replay.py`.
Matthew has two, Zachary three and Ryan two. Each holds 1 s and 2 s cues for tip
forward and tip back.

Code: `emg-tds/scripts/experiments/latch_duration.py`. It replays each session
through the band's fitter (`BandFit`) and the 3-of-3 reject spine at tau 0.7.
The fit uses penalty 0.01, 200 passes and no-op scale 0.4.

## Goal

The ordered-pair grammar used two atoms 0.5 to 4 s apart for four commands. On
the band it failed in one specific way. Sometimes the wearer's first atom did
not register. A stray second atom then stayed open, and the retry's first atom
closed it into the reverse command. The wearer has no way to see an atom
register. The LED sits under a jacket. The band has no motor or speaker.

One fix keeps the gestures and changes the grammar. Only a long hold of about
2 s may open a command. A short hold of about 1 s closes it. A stray short atom
then opens nothing. The fix needs the band to read hold length from its own
latches. This entry measures whether it can.

## Method

For each wearer, the script calibrates on one session and tests on the others,
as `within_splits` does. On each test session it takes every cue's first latch
inside the hit zone. The hit zone runs from cue onset to 3 s after release. The
script records how long that latch stayed active, in 250 ms windows. It splits
the results by hold length and by whether the latch named the right atom. It
also records every latch that starts in a negative block outside any cue zone.
Both of the band's feature sets get the same test: 64 band-power features and
four-band log covariance.

## Results

Latch length on cues where the latch named the right atom, in milliseconds:

| Features | Cue | n | 10th percentile | Median | 90th percentile |
|---|---|---|---|---|---|
| Band power | 1 s | 120 | 250 | 750 | 1750 |
| Band power | 2 s | 138 | 250 | 1000 | 2250 |
| Covariance | 1 s | 152 | 250 | 750 | 1500 |
| Covariance | 2 s | 165 | 500 | 1250 | 2000 |

The two distributions overlap almost entirely. Every threshold misreads a large
share of one hold length. Stray latches during negatives also read as long
often enough to open commands:

| Features | Threshold | 1 s cues read long | 2 s cues read short | Stray latches read long |
|---|---|---|---|---|
| Band power | 750 ms | 57% | 24% | 45% of 85 |
| Band power | 1000 ms | 48% | 39% | 24% of 85 |
| Band power | 1250 ms | 30% | 52% | 20% of 85 |
| Covariance | 750 ms | 64% | 14% | 30% of 44 |
| Covariance | 1000 ms | 41% | 21% | 20% of 44 |
| Covariance | 1250 ms | 27% | 36% | 18% of 44 |

We flashed the grammar anyway, at a 1000 ms threshold, and tried it on the band.
It did not hold up. The wearer still could not see the long first hold register,
so the failure moved instead of going away.

## Decision

Latch length cannot carry meaning on this model. At the best threshold, a
long-first grammar adds a 20 to 48% hold misread to every command. That sits on
top of the atom misreads.

The command set changed instead. A command is now one gesture or the same
gesture twice: {F, B, FF, BB}, in `emg-runtime/src/command_grammar.rs`. No bound
command reverses another. A failed attempt plus a blind retry can therefore
produce only the same gesture's other command, or nothing.

## Limits

The wearers followed 1 s and 2 s cues, but nobody asked them to make the two
lengths distinct. Only a recording of deliberate short taps against long holds
could reopen this question. The data is also one wearing each from three
people. The stray-latch rates rest on 44 to 85 events.
