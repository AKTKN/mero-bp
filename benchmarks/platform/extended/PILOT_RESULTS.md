# Verified extended-decoder pilots

The installed Linux x86-64 wheels ran on an offline workstation in separate
schema-4 stores. The five engines shared each physical sample and the exact
prepared matrix in its detector view. BB72 used Gong Z memory, six rounds
and p = 0.003. BB144 used Gong Z memory, 12 rounds and p = 0.003.

| Run | Paired physical shots | Decoder cases | Verified rows |
| --- | ---: | ---: | ---: |
| BB72 initial | 64 | 5 | 320 |
| BB72 continued | 128 | 5 | 640 |
| BB144 bounded | 16 | 10 | 160 |

The local continuation changed the allocation from two to three CPUs and
changed task sizes. The reader matched all 640 scientific rows to a fresh
128-shot run. The original 320 rows and their Parquet file hashes matched
the accepted 64-shot snapshot. The production configuration was prepared
and preflighted for three physical points and 30 cases.

## Recount by case

| Run | Decoder | View | Shots | Logical mismatch | Syndrome inconsistent | Either | Native nonconvergence | Tesseract low confidence |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BB72 initial | beamsearch_matrix | z_only | 64 | 0 | 0 | 0 | 0 | — |
| BB72 initial | mero_bp_matrix | z_only | 64 | 0 | 0 | 0 | — | — |
| BB72 initial | priortilt_matrix | z_only | 64 | 0 | 0 | 0 | 0 | — |
| BB72 initial | relay_bp_matrix | z_only | 64 | 1 | 1 | 1 | — | — |
| BB72 initial | tesseract_matrix | z_only | 64 | 0 | 0 | 0 | — | 0 |
| BB72 continued | beamsearch_matrix | z_only | 128 | 0 | 0 | 0 | 0 | — |
| BB72 continued | mero_bp_matrix | z_only | 128 | 1 | 0 | 1 | — | — |
| BB72 continued | priortilt_matrix | z_only | 128 | 1 | 1 | 1 | 1 | — |
| BB72 continued | relay_bp_matrix | z_only | 128 | 3 | 3 | 3 | — | — |
| BB72 continued | tesseract_matrix | z_only | 128 | 0 | 0 | 0 | — | 0 |
| BB144 bounded | beamsearch_matrix | xyz | 16 | 1 | 1 | 1 | 1 | — |
| BB144 bounded | mero_bp_matrix | xyz | 16 | 1 | 3 | 3 | — | — |
| BB144 bounded | priortilt_matrix | xyz | 16 | 7 | 9 | 9 | 9 | — |
| BB144 bounded | relay_bp_matrix | xyz | 16 | 12 | 15 | 15 | — | — |
| BB144 bounded | tesseract_matrix | xyz | 16 | 1 | 1 | 1 | — | 1 |
| BB144 bounded | beamsearch_matrix | z_only | 16 | 0 | 0 | 0 | 0 | — |
| BB144 bounded | mero_bp_matrix | z_only | 16 | 0 | 0 | 0 | — | — |
| BB144 bounded | priortilt_matrix | z_only | 16 | 0 | 0 | 0 | 0 | — |
| BB144 bounded | relay_bp_matrix | z_only | 16 | 2 | 4 | 4 | — | — |
| BB144 bounded | tesseract_matrix | z_only | 16 | 0 | 0 | 0 | — | 0 |

An em dash marks an undeclared role. The accompanying JSON and CSV reports
include exact Clopper–Pearson intervals, model and implementation IDs,
work-counter units, resources and provenance for these shared-graph settings.

## PBS rehearsal

A relocated offline bundle passed compute preparation and execution of
the generated PBS scripts under emulated job IDs. The rehearsal changed
the allocation from two CPUs to one and exactly matched the resumed and
fresh 128-shot results, including the 64-shot snapshot.

- Prefix digest `d46862e458689f81de7671492e538f2de5af7fc576712375a093ddec827451f7`
- Full scientific digest `974f5c4296f6e4e8feb3b3697d0a79ffced942cd888293d951705b339a7429ef`

Actual PBS execution awaits a working cluster login.
