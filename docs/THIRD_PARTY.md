# Attribution and dependency boundaries

MERO-BP's PriorTilt-style prior-offset construction cites Min Ye and Nicolas Delfosse, *PriorTilt: Decoding quantum LDPC codes with sparse perturbations of belief propagation priors*, arXiv:2611.13373 (2026). The citation and BibTeX are retained in the algorithm documentation. Official source: https://github.com/ionq-publications/PriorTiltDecoder.

This setup ships no PriorTilt, TEMPO or Relay decoder source/binary. Numerical conformance assets are selected user-supplied research data with recorded provenance. Implement the selected MERO equations independently; if future work deliberately vendors third-party source, retain its actual license and attribution in addition to the scientific citation.

The simulator is an external pinned dependency (`AKTKN/qec-decoder-sim`, code-family-extension). NumPy/SciPy, pybind11, scikit-build-core and rsmf remain dependencies, not copied source trees. No license choice for the new MERO repository is inferred from those dependencies or from the user's GitHub name. Preserve an existing user-provided repository license; local implementation and tests can proceed before the owner chooses a distribution license.
