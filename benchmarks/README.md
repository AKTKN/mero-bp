# Performance evidence

Phase 6 implements a reproducible kernel and public-batch benchmark. Use fixed input/ID sequences, separate sampling/conversion/decoding/aggregation, and report graph dimensions, total completed iterations, calls/second, shots/second, peak RSS, hot-loop allocations and runtime thread count. Compare the correct scalar baseline to each retained optimization on identical inputs. Store compact results under artifacts/summary; avoid machine-speed CI thresholds.
