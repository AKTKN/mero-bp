# Local verification

The Release build and all 43 pytest checks passed in the Conda
qec-decoder-sim environment. The 32-shot BB144 gate made 128 A rows
and 352 B rows with exact agreement across schedules and retained
files across resume. All 32 K=1 shots agreed with the Rust decoder's
correction, convergence and stopping sweep and matched the saved
historical outcomes. The same inspection also rendered the independent
family reports. [Smoke receipt](local-smoke.json)

The independent hold tests checked scalar forced trajectories,
integer-exact fixed-interval state, Rust random-stream reference values
and the original failure candidate. A separate BB144 check matched
147 shots including long-running Relay cases against the original
decoder and its saved results. The integer tests covered all ten
formats, signed rounding, accumulator bound, scalar traces and
fixed-cycle acceleration. Additional BB144 replays checked all ten
formats on the first 20 shots and four formats on 76 shots, with exact
literal replays of their longest-running cases.
