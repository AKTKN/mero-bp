# Cluster resource admission and analysis

`mero_bp.benchmark.run` validates the external decoder, installed pin, launch receipt and measured profile. The profile binds the point, view, case, dimensions, owned bytes, parameters, wheel and explicit task, microbatch, queue and writer sizes. Native preflight runs in a disposable process. The launcher reduces no scientific parameters. It checks the declared memory envelope with a 20 percent reserve and validates storage space and scratch placement.

The pilot command is deliberately bounded. Production requires a one-point, one-view, one-case configuration and a matching profile generated for the relevant installation and hardware. Native spawn workers own their decoder state, and native task and result reservations persist through writer consumption. PBS jobs enter the native private scratch context. Other jobs may supply `--scratch-base` or a private Slurm temporary directory. The durable path remains on persistent storage.

`scripts/plan_cluster.py` computes the resource envelope. `scripts/make_cluster_configs.py` validates replica configs and derives distinct physical seeds from the global index. `mero_bp.benchmark.analyze` consumes committed batches incrementally and rejects duplicate run and sample/case coverage. `scripts/build_wheelhouse.py` builds the pinned package archives and hashes each wheel and native binary for offline deployment.

See [the resource record](../phase_results/phase_06.md) for the tested machine and settings and [the cluster matrix](../cluster_test_matrix.md) for verification scope.
