# Cluster runner, resource admission and streaming analysis

Status: planned runtime modules. Setup utilities are implemented; actual MERO resource profiles and native runner are Phase 5–6 work.

Planned modules: python/mero_bp/benchmark/run.py, resources.py and analysis.py, with thin scripts. They import native circuit preparation, sampler, scheduler, checkpointing and storage; none is duplicated. Setup helpers scripts/plan_cluster.py and make_cluster_configs.py perform only transparent arithmetic and native-validated replica config generation.

Read cluster_execution.md, memory_budget.md, cluster_test_matrix.md and integration_contract.md. One production process owns one native run, one point/view/case and one writer. Spawned workers each own their decoder. Profiles bind model/parameter/wheel hashes, architecture, dimensions and runtime widths to measured peaks. Public I/O and native-owned capacity have explicit bounds; no hidden batch-by-mechanism output exists. Monitoring requests native graceful stop without changing decoding.

Track independent physical-replica seeds and global indices. Continue additional data at an unused index. Identical seeds across comparison decoders are intentional paired samples; duplicate coverage within pooled same-decoder replicas is rejected. Aggregates use batch-local arrays and fixed counters/histograms, versioned by native run ID and committed generation.

Required evidence includes real package imports, source pin, resolved scratch, resource discovery, exact native capacities, constructor/worker/coordinator peaks, thread counts, bounded backpressure, interruption/resume equivalence, bytes/file counts, offline wheel receipt, bounded analysis and actual rsmf figures. Parent records accepted phase evidence; setup probes do not count as new decoder tests.
