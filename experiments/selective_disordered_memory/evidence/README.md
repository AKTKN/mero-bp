# Local BB144 gate

The release-native build, 17 pytest cases, 128 matched BB144 shots (896
decoder rows), and rsmf analysis completed successfully in the installed
qec-decoder-sim environment. The smoke replay changed checkpoint sizes and
job rank assignments and found exact equality in stored results. A repeated
rank added zero rows and left completed files intact. The diagnostic replay,
32-shot timing pass, and the three rendered plots also completed.
[Smoke counts](local-smoke.json)

Independent validation evaluated 307 BB144 shots and 2,149 decoder rows,
including unconverged runs at the full 18,080-iteration budget. It checked
all parity and logical projections and compared warmup traces and shared
memory fields on three multi-leg shots. No nonfinite decoder update was
observed.

The p=0.0025 input model hash is
`065681b9efcb91390eb34df111bb891aea6b6b847266c311507c8835ac2a5bf4`.
The raw DEM SHA-256 is
`2bcbd7641ec9d7d35dd6d03364c41c700732e0481556cd6a7b4b26df53146e69`,
and the sample-set identity is
`4b4e278cc639515a7a7d844f005a8e0bb817e87c9c2089137c19118a27888b5c`.
See the [experiment README](../README.md) for the commands and environment.
