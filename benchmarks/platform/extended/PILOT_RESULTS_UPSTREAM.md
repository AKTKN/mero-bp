# Upstream decoder pilot results

The Gong pilots ran all five native engines from independently installed packages on CPython 3.12.16, Linux x86-64 and glibc 2.35. Every case at a point received the same underlying physical shot and observable truth. Both views used raw DEM preprocessing with exact joint detector and observable support. These are bounded integration runs at p = 0.003.

## BB72 Z-only

The six-round 64-shot campaign committed 320 rows. The continuation used two workers and 12-shot tasks. It matched all 640 rows from a separate one-worker fresh run with 16-shot tasks. The accepted prefix matched all 320 scientific rows and all five original Parquet SHA-256 values. The lock SHA-256 was `a387164ea363451fd16a50a63cba6208b7adb791570b381967b840dce9bd07cf`.

| Decoder | Logical mismatches at 64 | Syndrome inconsistencies at 64 | Logical mismatches at 128 | Syndrome inconsistencies at 128 |
| --- | ---: | ---: | ---: | ---: |
| MERO-BP | 1 | 0 | 2 | 0 |
| Relay-BP | 1 | 1 | 3 | 4 |
| PriorTilt | 1 | 1 | 4 | 2 |
| BeamSearch | 1 | 0 | 1 | 0 |
| Tesseract | 0 | 0 | 1 | 0 |

The 128-shot counts for the union of logical mismatch or syndrome inconsistency were 2, 4, 4, 1 and 1 in table order. PriorTilt reported two native nonconvergences. Tesseract reported zero low-confidence results. The two-worker continuation used a 4 GiB budget and peaked at 631 MiB sampled process-tree RSS.

## BB144 full and Z-only

The twelve-round pilot committed 160 rows across both views on 16 paired physical shots. It ran with one worker, a 4 GiB budget and a one-shot native microbatch. The sampled process-tree peak was 913 MiB with zero worker restarts. The lock SHA-256 was `67766783a7d3f6f0c06cc37509771e6e9c8cb0b7b4169063b9f2de0c21ba1720`.

| Decoder | Full logical mismatches | Full syndrome inconsistencies | Z-only logical mismatches | Z-only syndrome inconsistencies |
| --- | ---: | ---: | ---: | ---: |
| MERO-BP | 1 | 3 | 0 | 0 |
| Relay-BP | 9 | 14 | 0 | 0 |
| PriorTilt | 6 | 7 | 0 | 0 |
| BeamSearch | 0 | 0 | 0 | 0 |
| Tesseract | 0 | 0 | 0 | 0 |

PriorTilt reported seven native nonconvergences in the full view and zero in Z-only. Tesseract reported zero low-confidence results in both views. The three-rate BB144 research configuration prepared and preflighted all 30 cases with the 4 GB PBS profile. Production decoding remains unstarted.

## Native packages and deployment

Tesseract used the official `tesseract-decoder==0.1.1.dev20261117025421` wheel and a dedicated subprocess. A separate BB72 run in the same environment with Tesseract unselected matched all 256 typed rows from the other four engines. The public BeamSearch implementation at `5100dc0520672ed2c5b3801f02e62eeb88bd3613` ran through an independent pip package built with a packaging shim. PriorTilt used the pinned upstream F64 Rust implementation. BeamSearch exposes syndrome consistency, and Tesseract exposes both syndrome consistency and low confidence. Work counters are available only where the engine provides them. [Installation and native compatibility](https://github.com/AKTKN/qec-decoder-sim/blob/ca3bab60a13f770c4afc274ccc0d0cd25d006d2f/docs/development/package_first/INSTALL.md)

The catalog records the presence of BeamSearch's `ldpc` dependency in source provenance. The new BB72 catalog request uses a different sample identity from the archived patched-engine pilot while retaining the same raw DEM and model bytes. Replay of the historical campaign under its matching packages preserved its archived rows and original Parquet hashes. [Historical pilot](PILOT_RESULTS.md)

The generic shell launcher and the generated scripts passed local PBS emulation with Python disabled on the emulated login node. Real PBS execution awaits a working cluster login. [Cluster start](CLUSTER_START.md)
