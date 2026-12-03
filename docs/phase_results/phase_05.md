# Phase 5 — Pinned native factory and launch wrapper

The actual native loader compiled `mero_bp.integrations.qec_decoder_sim:create_decoder` at simulator main `ab548e71034f02f7458d0dd035e20768a6c8b319`. The adapter supplied raw-only requirements, raw cost artifact identity, and `mero_bp.iterations`/`mero_bp.converged` metadata. It used the projected detector shape, preserved all twelve BB72 observable columns, and requested no final marginals. Verified fallback and invalid workspace caps and prior range enforcement on real native views.

Executed `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests/integration/test_native.py` with the scalar wheel installed. Both standard 32-shot/two-p/two-view configurations produced 128 evaluated rows. Serial and spawned execution matched predictions, original costs, iterations and convergence by sample/case/shot identity. Surface produced one endpoint error at p=.003 in Z-only view and zero in the other three cases. BB72 produced zero endpoint errors in all four cases. The spawned runs took 1.064 s and 4.324 s, with sampled process-tree peaks 204,046,336 B and 260,800,512 B.

The partial-store stop and resume test produced the same 128 committed rows as uninterrupted execution. PBS preflight resolved private staging in a disposable subprocess. `python scripts/run_native.py build/native-pilot-bb72.yaml --pilot --report build/pilot-bb72-preflight.json` then ran a 128-shot, 3-worker resource pilot at p=.005. It committed 128 rows and two Parquet files and reported a sampled tree peak of 367,673,344 B.

Simulator sources used for subsequent work came from Git archive of the exact pin. The adjacent checkout is used only as an object source for that archive.

Phase 4 commit: `bd54b25`. Push is blocked by the absence of a MERO-BP remote.
