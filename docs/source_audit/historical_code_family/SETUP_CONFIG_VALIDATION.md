# Validation of the four MERO-BP setup smoke configurations

Validated against the user-selected qec-decoder-sim branch `feat/code-family-extension`, exact commit `81672c938bb7dc2c7fd3cfa9223eb44c83d3a3ae`, using its actual imported source and Stim 1.16.0.

| Configuration | Physical points | Decoder/view cases per point | Shots per point | Total decoder rows |
|---|---:|---:|---:|---:|
| `configs/smoke_surface_minimal.yaml` | 2 | 2 | 32 | 128 |
| `configs/smoke_bb72_minimal.yaml` | 2 | 2 | 32 | 128 |
| `configs/smoke_surface.yaml` | 8 | 1 | 1,024 | 8,192 |
| `configs/smoke_bb72.yaml` | 4 | 1 | 1,024 | 4,096 |

All four files parsed through `ExperimentSpec.from_yaml`. They select only the agreed MERO external factory, declare the two correct namespaced metadata fields, use fixed 256-shot DEM sampling blocks with root seed 20261203, and disable detector storage. Minimal fixtures exercise xyz and z-only views; the figure configurations use z-only views. The surface figure uses d=3 and d=5 with rounds equal to distance. The BB figure uses standard BB72 with six rounds and all 12 logical observables.

At the largest physical error probability in each configuration, every configured code distance and view was built through the native provider and prepared with strict raw-only DEM settings. Sparse matrix shapes were checked, no decomposed artifacts were produced, and every mechanism prior was finite and strictly in `(0,0.5)`. At p=.005 the maximum prior was approximately .02543 for the tested surface points and .01775 for BB72.

The validation did not import or instantiate a MERO factory, decode shots, execute a native benchmark, or render figures. The detailed JSON records configuration hashes, exact counts, model dimensions, prior ranges and model hashes. Rerun configuration validation if a YAML changes before delivery.

The integration document references the selected branch. Its mentions of later PBS features explicitly exclude them. The final setup configs use `storage.path: ../runs/...`. All four were reparsed after this path-only change, and their output paths resolve under the repository-root `runs/` directory. Current file hashes are recorded in the JSON. The prior circuit/DEM checks were retained because no scientific configuration changed; they were not rerun solely for the output-path edit.
