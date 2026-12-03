# Module documentation index

These documents are initial contracts. During implementation replace planned signatures with actual symbols and record tests. Keep them brief enough for a successor agent to read before editing.

| Document | Owned implementation area |
|---|---|
| graph.md | H/O sparse topology, prior and input normalization |
| numeric_units.md | C2V, variable arithmetic, clipping, parity and cost |
| memory.md | Marginal rings, strength and C2V history |
| offset.md | Window summaries, phases and keyed RNG |
| engine.md | Workspace reset, chronological scheduler and first-stop |
| python.md | Configuration/results, bindings, GIL and ownership |
| integration.md | Native factory, raw DEM, descriptor and result translation |
| evaluation.md | Native run reader, metrics, aggregate data and rsmf plots |
| cluster.md | Import-based runner, measured resource admission, replicas and offline deployment |

Each module document records current status; exact symbols and files; inputs/outputs with shapes and dtypes; old/new-state mutation order; buffer ownership and memory cost; tests/goldens; and material performance evidence. Link phase evidence instead of pasting full logs.
