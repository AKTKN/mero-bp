# Repository scripts

`validate_setup.py` is executable now and uses only the standard library by default. It verifies the setup structure, frozen defaults, selected upstream pin and fixture integrity. `--verify-delivery` additionally verifies SHA256SUMS before local edits. `--with-simulator` parses the native YAML configurations after installing the pinned optional dependency; it does not run decoding.

Implementation phases add narrowly scoped scripts for local environment reporting, source-pin verification, profiling, native run launching, aggregate analysis and plotting. Use the native simulator's runtime rather than creating another scheduler. Scripts that spawn workers must have a main guard. Keep paths portable relative to this repository or explicit CLI arguments, with no dependency on the original chat workspace.

## Main/cluster helpers

plan_cluster.py prints allocation/transport/writer/disk arithmetic. Example peaks are unmeasured. Native writer-row bytes remain independent of measured compressed Parquet bytes/row. make_cluster_configs.py requires pinned qec-decoder-sim/PyYAML; it rejects unknown native keys and duplicate YAML keys before preparing configs. Use a new config directory, persistent output root and first unused replica index. Neither tool starts a simulation or submits jobs.

Run `python -m unittest discover -s tests/setup -v` for helper checks. Optional native config tests explicitly skip when the simulator is absent. The real import-based runner, admission/monitoring and streaming analyzer are Phase 5–7 implementations under python/mero_bp/benchmark with thin script entry points.
