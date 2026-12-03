# C++ core instructions

Read root AGENTS.md and the numerical contract before editing. Keep Python, simulator, file I/O and plotting dependencies out of the core. Use C++17, contiguous arrays, explicit ownership and one runtime thread.

Maintain separately testable graph, parameter, check-update, variable-update, memory/history, offset/RNG, hard-decision, workspace and engine modules. Small inline helpers are acceptable; do not collapse everything into an opaque monolithic decoder for performance.

Every changed calculation needs independent expected-value tests. Signed-zero and floating-point association are part of the selected default semantics. Do not enable FMA/fast-math or use a differently ordered sum to repair performance. Default offset history can be node-summary based; test against a full-history oracle.

The parent controls shared headers/CMake integration and commits. Children edit only assigned files. Record public function dimensions, state inputs and mutation order in the corresponding docs/modules file.
