# Phase 2 — History, RNG and offsets

The standalone tests compare initialized, wrapped and recomputed history to an independent physical-slot oracle at equal and unequal windows. They replay supplied keyed RNG known answers and compare node-summary offsets to a full-edge-history oracle across all three absolute phases and custom period/window combinations. The implementation retains every parameter and the original fixture bytes.

Executed `cmake --preset PRESET && cmake --build --preset PRESET --parallel 2 && ctest --preset PRESET` for dev, release and asan. Each passed 2/2 with status zero. The offset implementer also ran a strict warning-only compile with status zero. See [history](../modules/memory.md) and [offsets](../modules/offset.md).

Phase 1 commit: `0486311`. Push is blocked by the absence of a MERO-BP remote.
