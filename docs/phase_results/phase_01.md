# Phase 1 — Sparse graph and numeric units

The parent and independent tester checked canonical CSR ownership and ordering, empty rows, isolated columns, high observable counts, tied and signed-zero check messages, ordered prefix/suffix updates, old edge history and prior-only correction weight. The graph implementer separately compiled with `-Wconversion -Wshadow`. The test oracle excludes a recipient directly and does not use the two-minimum implementation.

Executed `cmake --preset PRESET && cmake --build --preset PRESET --parallel 2 && ctest --preset PRESET` for dev, release and asan. Each passed 1/1 CTest and exited zero. The test executable checks 250 generated check rows for both syndrome signs and exercises the hand-derived and capacity cases. See [graph](../modules/graph.md) and [numerical units](../modules/numeric_units.md).

Phase 0 commit: `8799688`. Phase 1 push is blocked by the absence of a MERO-BP remote.
