# Phase 8 — Independent final audit and user review

You are the parent implementation agent. Audit the actual installed package, numerical implementation, native integration and generated smoke artifacts. The goal is a concrete reviewable deliverable. Completion of an agent checklist does not replace the user's final acceptance.

## Independent audit allocation

Read all accepted phase records, `STATUS.md`, the normative specifications, module documents and final changed files. Assign an auditor who did not author the affected code to each independent area:

1. Numerical C++ algorithm and parameter propagation.
2. Python ownership/batch behavior and native simulator integration.
3. Reproducible experiment evidence, statistics and figure rendering.

Give each auditor exact source pins, fixture locations, commands and expected outputs. Require concrete findings with file/symbol references and reproducible failures. The parent reproduces and resolves substantive findings, integrates corrections, reruns affected gates, and then reruns the final gate. No runtime redesign, new decoder family or new parameter search belongs in this phase.

## Numerical and interface acceptance

Verify the package contains only MERO-BP at runtime. Confirm the current marginal excludes direct common memory, the common memory enters V2C, the destination correction uses old h, all C2V use previous V2C, the first two updates use ordinary min-sum while histories advance, and offsets obey their completed-history/absolute-round schedule. Check the exact gamma coefficients, windows, lambda, clip, phase values, original-prior weight and keyed RNG against the default snapshot. Every tunable must be configurable and omitted values must reproduce the defaults.

Run the tiny hand-derived H/syndrome/prior tests, every numerical-unit test, active-history/phase-boundary tests, selected archived conformance shots and supported sanitizer checks. Exact hard decisions, first-stop iterations and predictions must agree. Record any intentionally platform-specific libm comparison separately from the explicit-LLR conformance path. Do not regenerate expected values merely to accept a failure.

Build a distributable wheel and install it into a clean environment outside the source tree. Verify `import mero_bp`, constructor parameter handling, `decode`, `decode_batch`, packed/unpacked representations, empty and noncontiguous inputs, `get_detail`, ownership after subsequent calls, deterministic default/explicit IDs and the nonreentrant-instance guard. Confirm core import does not require the optional simulator or plotting packages.

Check that standalone and batch outputs include observable predictions, original-prior correction weight, iterations and convergence, with final marginals only when requested. Reject dtype/shape truncation, accidental detector reordering, unknown configuration keys and mutation of caller input. Confirm uint32 iteration metadata cannot overflow under accepted parameter values.

## Native integration and resource acceptance

Verify the pinned merged-main `qec-decoder-sim` source, its external `module:factory` path, raw-only `DecoderRequirements`, declared descriptor/metadata schemas and model/cost hashes. Confirm `dem_matrices` preserves the raw mechanism order, the adapter receives already projected local detectors, and actual observables never influence decoding. Do not approve a fake integration based only on a mock API.

Reproduce a small native surface task and BB72 task from the installed wheel. Confirm all 12 BB72 observable columns survive conversion and prediction. Verify one-versus-multiple process execution and resume behavior on the declared compact integration checks. Native outputs, counters and manifests must reflect actually executed work.

Check the decoder's measured runtime thread count, graph/workspace memory and hot-loop allocation behavior. Confirm reuse of one workspace per decoder, bounded batch buffers, no production trajectories and no unexpected internal process/thread pool. State actual speed and memory measurements with their graph, machine and batch context; do not claim a hardware-independent maximum speed.

## Data and figure acceptance

Recompute aggregate endpoint counts, nonconvergence, iteration summaries, code-family-specific per-round transforms and confidence bounds from saved committed results. Check surface parity and BB block-survival metrics are not interchanged. All configured smoke points must be accounted for with actual counts and statuses; zero-event limits must be rendered as limits. Recreate the PDF and its rasterized PNG from saved aggregate data without rerunning decoding.

Inspect the actual delivered figures. Verify fonts/size, log axes, labels, legends, confidence bounds and code/round/view identification. Confirm data, figure, source and configuration hashes match the final evidence record. Verify the documented setup, build, test, integration, run and plot commands are sufficient for another agent to continue without reconstructing the conversation.

## Final documentation and Git

Update README installation and usage examples, algorithm/default documentation, PriorTilt attribution, module guides, source/dependency pins, known practical limitations and `docs/phase_results/phase_08.md`. Remove stale setup claims and unimplemented examples. Keep the history of actual phase results and resolved decisions. Do not add a license or release publication step without an existing project choice.

The parent runs the final gate, reviews the diff, commits intended files and pushes to the configured MERO repository branch. Verify the push. Record a blocked push accurately if access or remote configuration prevents it; never fabricate a remote result or force-push around protections.

Set `STATUS.md` to `AWAITING_USER_ACCEPTANCE`. The final user-facing report must identify the implemented API, tested algorithm/defaults, actual numerical and integration checks, measured resource/performance results, exact smoke counts and figure locations, and reproducible commands. Present the PDF/PNG for inspection. Ask the user to judge the delivered result, as requested in the project goal. Do not mark the project complete until the user explicitly accepts it. Continue with any concrete corrections the user requests.

## Merged-main and cluster gate

Independently audit current main source pin, all resource-profile identities, actual native-owned bytes, large-input rejection/chunking, one-thread core, process multiplication, native buffer/queue limits, one-writer storage, scratch path, task-tail shutdown and bounded streaming analysis. Review the actual bounded resource receipt and clean offline wheel import. Verify the original algorithm/default/fixture bytes have not changed as a resource shortcut. Distinguish source-audit tests, implementation tests, real smoke output and unexecuted production-scale claims. Preserve AWAITING_USER_ACCEPTANCE until the user accepts.
