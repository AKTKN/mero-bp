# Source attribution

The C++ implementation is independent and uses numeric semantics audited against the named source revisions. The Gong reference harness reads the specified Git objects from a local clone and applies the recorded minimal instrumentation patch for the oracle. Gong's source files retain their original notice headers. The compact reference circuit and sampling witness are derived from those objects.

- A. Gong, S. Cammerer and J. M. Renes, [Toward Low-latency Iterative Decoding of QLDPC Codes Under Circuit-Level Noise](https://arxiv.org/abs/2403.18901), [SlidingWindowDecoder 05d6b1f](https://github.com/gongaa/SlidingWindowDecoder/tree/05d6b1f478f2b044effdc7477278647dfb99db07). The pinned revision has no repository-level license file. The reference harness loads it from a local checkout.
- M. Ye and N. Delfosse, [PriorTilt](https://arxiv.org/abs/2611.13373), [PriorTiltDecoder 8eefd37](https://github.com/ionq-publications/PriorTiltDecoder/tree/8eefd37d694b5942fe60ec6d5c82ce97f3d2a450). Copyright IonQ, CC BY-NC-SA 4.0 as stated in the source.
- T. Müller et al., [Improved Belief Propagation Is Sufficient for Real-Time Decoding of Quantum Memory](https://arxiv.org/abs/2506.01779), [relay 5eb5b8f](https://github.com/trmue/relay/tree/5eb5b8fc61b2169066962ef90e4a6826024b5565). Copyright IBM, Apache License 2.0.
- qec-decoder-sim supplies Gong circuit preparation, semantic detector data, exact matrix construction and Stim sampling. LDPC's BP-OSD implementation is used in the BB72 validation gate.
