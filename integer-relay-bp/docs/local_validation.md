# Local validation

The workstation used GCC 11.4.0 in Release mode with no fast-math or
FMA contraction, CMake 3.22, Conda qec-decoder-sim Python 3.12.16,
pybind11 3.1.0 and Stim 1.16.0. CTest passed both the exhaustive native
and independent scalar-reference tests. The scalar oracle matched 2,520
intermediate states and 288 first-solution and sharding records.
ASan/UBSan passed the standalone native arithmetic test. The existing
MERO Release regression suite passed 6/6. Workflow and analysis pytest
passed 6/6.

A scikit-build wheel was installed into a private directory and imported
from outside the checkout. Wheel SHA-256
`9e500702e431273c5af28f2999ea91a3123fec3d196569694d086271cc1ccb6d`.
The BB144 smoke used that wheel and ran 1,000 matched shots for each of
the 19 distinct configurations. [Raw event counts](../evidence/local_smoke.csv)
include per-arm process CPU time for that parallel smoke, which is useful
for sizing but distinct from the controlled serial timing report.

At p=.0025, the historical raw DEM is
`2bcbd7641ec9d7d35dd6d03364c41c700732e0481556cd6a7b4b26df53146e69`
and the historical Stim sample recipe is
`4b4e278cc639515a7a7d844f005a8e0bb817e87c9c2089137c19118a27888b5c`.
The graph has 936 original checks, 8,784 fault variables and 30,672
edges. The local test matched 256 BB144 decoded records between one
worker, three-worker reordered resume, and immutable pilot-prefix reuse.
A packed materialization test compared syndrome and observable rows
byte for byte across a deliberately unaligned extension boundary and
matched FP-EXISTING and INT4-IBM decoder outputs. A separate release
probe compared six integer formats against the same kernel with exact
cycle skipping disabled and matched all 48 BB144 corrections and
stopping records.

For primary storage budgeting, the 95 million unique decoder rows contain
1.615 GB of uncompressed record payload, before checkpoint headers and
diagnostics and before compression. The shared physical cohort is 595 MB
of bit-packed rows for the five rates. Pilot storage and publication
receipts are additional. Measured PBS pilot CPU and RSS determine the
primary ranges and appear in `state/plans/primary-estimates.json`; the
family totals appear in `state/plans/primary-resources.json`.
