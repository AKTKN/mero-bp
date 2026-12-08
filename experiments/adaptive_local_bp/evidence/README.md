# Local evidence

The direct C++17 release build and 35 pytest cases completed successfully
in the installed qec-decoder-sim environment. The 30 native cases cover
scalar trajectories for all 13 arms and the five analysis cases cover
paired inference, coverage, timing replay and PDF generation.

The exact previous BB144 model and reference checkpoint supplied the
256-shot smoke. All 3,328 adaptive decoder rows and diagnostic records
matched between serial and split execution. The retry wrote zero new
rows. A stratified 42-shot subset including late and capped trajectories
matched standalone decoding and historical Relay-BP-1. The 121-sweep
hybrid transition and cap were exercised.
[Smoke receipt](local-smoke.json)

An independent kernel comparison used the original DENSE-U kernel at
the 60-sweep cap and the new MS-F kernel on the same 256 shots. The
corrections, convergence flags and stopping sweeps matched exactly on
all shots. The global BB144 coloring contains 24 layers with a maximum
of 54 checks in one layer.
