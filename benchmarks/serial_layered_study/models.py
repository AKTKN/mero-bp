"""One offline Stim DEM and a replayable, independently seeded split per physical point."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "benchmarks/platform/priortilt_paper/catalog/matrix_audit.json"
BLOCK = 256
SEEDS = {"dev": 2026121301, "test": 2026121302}
CODES = {"bb144": (144, 12, 12), "bb72": (72, 12, 6), "gb102": (102, 22, 9)}
RATES = {
    "bb144": (0.004, 0.003, 0.002),
    "bb72": (0.002, 0.003, 0.004),
    "gb102": (0.001, 0.002, 0.003),
}


def _sha(buffer):
    return hashlib.sha256(buffer).hexdigest()


def _json(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fingerprint(arrays):
    digest = hashlib.sha256()
    for name, arr in sorted(arrays.items()):
        digest.update(_json([name, arr.dtype.str, arr.shape]).encode())
        digest.update(memoryview(np.ascontiguousarray(arr)).cast("B"))
    return digest.hexdigest()


def _paper_circuit(code, p, basis):
    import stim

    # All GB rates use exactly the same physical locations. Only the rates are changed.
    source_rate = 0.002 if code == "gb102" else p
    audit = json.loads(AUDIT.read_text())
    entry = next(
        row
        for row in audit["points"]
        if row["code"] == code and row["memory_basis"] == basis and row["p"] == source_rate
    )
    portable = Path(
        os.environ.get("QEC_PAPER_PORTABLE_ROOT", ROOT / "runs/priortilt_paper/inputs/portable")
    )
    root = ROOT / "runs/priortilt_paper/validation/portable-readback"
    rel = Path(entry["portable_lock"]).with_name("source.stim")
    path = next((base / rel for base in (portable, root) if (base / rel).is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Provide {rel} under QEC_PAPER_PORTABLE_ROOT per {AUDIT.parent}")
    source = path.read_bytes()
    if _sha(source) != entry["source_sha256"]:
        raise ValueError(f"Circuit source hash mismatch for {path}")
    provenance = {
        "recipe": entry["recipe"],
        "author_revision": audit["author_revision"],
        "artifact_path": entry["artifact_path"],
        "source_sha256": entry["source_sha256"],
        "source_p": source_rate,
    }
    if code == "gb102":
        # The author source has heterogeneous movement, preparation and readout noise.
        # A common event probability is the study intervention, including at p=.002.
        source, changes = re.subn(
            rb"(?m)^((?:DEPOLARIZE[12]|MX?)\()[^)]*(?=\))",
            lambda match: match[1] + str(p).encode(),
            source,
        )
        provenance.update(noise="uniform-at-existing-GB-locations", modified_lines=changes)
    else:
        provenance.update(noise="author-uniform", audited_dem_sha256=entry["raw_dem_sha256"])
    circuit = stim.Circuit(source.decode())
    for op in circuit:
        if op.name in {"DEPOLARIZE1", "DEPOLARIZE2", "M", "MX"} and op.gate_args_copy() != [p]:
            raise ValueError("Nonuniform channel in the paper circuit")
    return circuit, provenance


def _gong_circuit(p, basis):
    import stim
    from qec_decoder_sim.circuits import _bbcode_circuit_builder as builder
    from qec_decoder_sim.codes.code_factory import BBCodeSpec

    # Preserve all noisy gates in the Gong two-sector circuit. Select its memory
    # detectors before extracting the DEM, so each error bit is a projected mechanism.
    full = builder.build_bb_ibm_noisy_stim_circuit(
        BBCodeSpec(6, 6, (3,), (1, 2), (1, 2), (3,)),
        num_rounds=6,
        basis=basis.lower(),
        use_both=True,
        hzh=False,
        p=p,
    ).circuit
    selected = stim.Circuit()
    for op in full.flattened():
        if op.name == "DETECTOR":
            ancilla = op.gate_args_copy()[0]
            if not (0 <= ancilla < 36 or 108 <= ancilla < 144):
                raise ValueError("Unsupported Gong detector coordinates")
            if (ancilla < 36) != (basis == "X"):
                continue
        selected.append(op)
    return selected, {
        "recipe": "gong-bb72-single-sector",
        "noise": "gong-uniform",
        "source_sha256": _sha(str(full).encode()),
        "builder_sha256": _sha(Path(builder.__file__).read_bytes()),
    }


def _rounds(circuit, n, rounds):
    # The author files have no coordinates. Each cycle measures n ancillas
    # across both sectors. The final n data measurements form round 'rounds'.
    measured = 0
    times = []
    for op in circuit.flattened():
        if op.name in {"M", "MX", "MR", "MRX"}:
            measured += len(op.targets_copy())
        if op.name == "DETECTOR":
            refs = [measured + t.value for t in op.targets_copy()]
            if not refs or min(refs) < 0 or max(refs) >= measured:
                raise ValueError("Unexpected detector record reference")
            latest = max(refs) // n
            coords = op.gate_args_copy()
            if coords and (len(coords) != 3 or coords[1] != latest):
                raise ValueError("Detector coordinate disagrees with measurement epoch")
            times.append(latest)
    expected = np.repeat(np.arange(rounds + 1), n // 2)
    if measured != n * (rounds + 1) or not np.array_equal(times, expected):
        raise ValueError("Unexpected detector time blocks")
    return np.asarray(times, dtype=np.int32)


@dataclass
class Model:
    H: csr_matrix
    O: csr_matrix
    prior: np.ndarray
    times: np.ndarray
    meta: dict
    _dem: object = field(default=None, repr=False)
    _packed: np.ndarray | None = field(default=None, repr=False)
    _offsets: np.ndarray | None = field(default=None, repr=False)

    def arrays(self):
        return {
            "hptr": self.H.indptr,
            "hidx": self.H.indices,
            "optr": self.O.indptr,
            "oidx": self.O.indices,
            "prior": self.prior,
            "times": self.times,
        }

    def save(self, path, *, split="dev", shots=4096):
        """Sample a single explicit split locally. Each zlib member is one fixed block."""
        if (
            self._dem is None
            or split not in SEEDS
            or type(shots) is not int
            or shots <= 0
            or shots % BLOCK
        ):
            raise ValueError("Require a freshly built model and a whole number of blocks")
        from qec_decoder_sim.benchmark.sampling import sample_set_id

        identity = _identity(self, split)
        offsets = [0]
        data = bytearray()
        for i in range(shots // BLOCK):
            s, o, e = sample_block(self, split, i)
            verify_truth(self, s, o, e)
            packed = b"".join(
                np.packbits(x, axis=1, bitorder="little").tobytes() for x in (s, o, e)
            )
            data.extend(zlib.compress(packed, level=1))
            offsets.append(len(data))
        meta = dict(
            self.meta,
            split=split,
            shots=shots,
            root_seed=identity.root_seed,
            sample_set_id=sample_set_id(identity),
            block_size=identity.block_size,
            seed_scheme_version=identity.seed_scheme_version,
            data_sha256=_sha(data),
            truth_rows_verified=shots,
            truth_mismatches=0,
        )
        with Path(path).open("xb") as f:
            np.savez(
                f,
                **self.arrays(),
                meta=np.array(_json(meta)),
                packed=np.frombuffer(data, dtype=np.uint8),
                offsets=np.array(offsets),
            )
        return meta


def build_model(code, p, basis="X"):
    """Prepare a local raw single-sector DEM. Requires Stim and qec-decoder-sim."""
    import stim
    from qec_decoder_sim.benchmark.dem import dem_matrices, strict_dem

    code, basis = code.lower(), basis.upper()
    if code not in RATES or p not in RATES[code] or basis not in ("X", "Z"):
        raise ValueError("Unsupported physical point")
    n, k, d = CODES[code]
    circuit, source = _gong_circuit(p, basis) if code == "bb72" else _paper_circuit(code, p, basis)
    times = _rounds(circuit, n, d)
    raw = str(strict_dem(circuit, decompose_errors=False))
    dem_hash = _sha(raw.encode())
    if "audited_dem_sha256" in source and dem_hash != source["audited_dem_sha256"]:
        raise ValueError("BB144 raw DEM differs from the campaign audit")
    dem = stim.DetectorErrorModel(raw)
    matrices = dem_matrices(dem)
    h, o, prior = matrices.H, matrices.O, matrices.priors
    if h.shape != (len(times), dem.num_errors) or o.shape != (k, dem.num_errors):
        raise ValueError("Matrix dimensions inconsistent with physical point")
    if not np.all((prior > 0) & (prior < 0.5)):
        raise ValueError("Study requires finite positive LLRs")
    meta = dict(
        source,
        code=code,
        basis=basis,
        p=p,
        n=n,
        k=k,
        distance=d,
        rounds=d,
        circuit_sha256=_sha(str(circuit).encode()),
        raw_dem_sha256=dem_hash,
        shape=list(h.shape),
        edges=h.nnz,
        stim_version=stim.__version__,
        preparation_cpu=platform.machine(),
        python_version=platform.python_version(),
        packages={
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "stim", "qec-decoder-sim")
        },
    )
    model = Model(h, o, prior, times, meta, _dem=dem)
    meta["model_hash"] = _fingerprint(model.arrays())
    return model


def load_model(path):
    """Read once per point. Workers need only NumPy and SciPy, without Stim or source files."""
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(f["meta"].item())
        prior = f["prior"]

        def matrix(name):
            ptr, idx = f[name + "ptr"], f[name + "idx"]
            data = np.ones(idx.size, dtype=np.uint8)
            return csr_matrix((data, idx, ptr), shape=(ptr.size - 1, prior.size))

        model = Model(
            matrix("h"),
            matrix("o"),
            prior,
            f["times"],
            meta,
            _packed=f["packed"],
            _offsets=f["offsets"],
        )
    if (
        meta["model_hash"] != _fingerprint(model.arrays())
        or meta["data_sha256"] != _sha(model._packed)
        or meta["root_seed"] != SEEDS.get(meta["split"])
        or meta["block_size"] != BLOCK
        or meta["shots"] != (len(model._offsets) - 1) * BLOCK
        or model._offsets[0] != 0
        or model._offsets[-1] != len(model._packed)
        or not np.all(np.diff(model._offsets) > 0)
    ):
        raise ValueError("Model, sampling identity or archive integrity mismatch")
    return model


def _identity(model, split):
    from qec_decoder_sim.benchmark.models import SamplingIdentity

    return SamplingIdentity(model.meta["raw_dem_sha256"], SEEDS[split], model.meta["stim_version"])


def sample_block(model, split, block):
    """Return contiguous uint8 syndrome, logical bits and mechanism truth in absolute shot order."""
    if split not in SEEDS or type(block) is not int or block < 0:
        raise ValueError("Invalid split or block")
    sizes = (model.H.shape[0], model.O.shape[0], len(model.prior))
    if model._dem is not None:
        from qec_decoder_sim.benchmark.sampling import block_seed

        seed = block_seed(_identity(model, split), block)
        rows = model._dem.compile_sampler(seed=seed).sample(
            shots=BLOCK, bit_packed=True, return_errors=True
        )
    else:
        if model.meta["split"] != split or block >= len(model._offsets) - 1:
            raise ValueError("Split or block outside the offline archive")
        lo, hi = model._offsets[block : block + 2]
        raw = zlib.decompress(model._packed[lo:hi])
        widths = [(width + 7) // 8 for width in sizes]
        if len(raw) != BLOCK * sum(widths):
            raise ValueError("Invalid packed block size")
        chunks = np.split(np.frombuffer(raw, np.uint8), np.cumsum(widths[:-1]) * BLOCK)
        rows = [x.reshape(BLOCK, w) for x, w in zip(chunks, widths)]
    return tuple(
        np.unpackbits(x, axis=1, count=width, bitorder="little") for x, width in zip(rows, sizes)
    )


def verify_truth(model, s, o, truth):
    """Audit against the actual Stim outputs, before any decoder sees a syndrome."""
    for target, matrix in ((s, model.H), (o, model.O)):
        if not np.array_equal((matrix @ truth.T).T & 1, target):
            raise ValueError("Stim sampled bits disagree with independent sparse parity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=SEEDS, required=True)
    parser.add_argument("--code", choices=CODES)
    parser.add_argument("--basis", choices=("X", "Z", "all"), default="all")
    parser.add_argument("--p", type=float)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    count = 0
    for code, rates in RATES.items():
        if args.code and args.code != code:
            continue
        for p in rates:
            if args.p is not None and args.p != p:
                continue
            if code == "bb144" and p != 0.004 and args.split == "dev" and args.p is None:
                continue
            for basis in ("X", "Z"):
                if args.basis not in ("all", basis):
                    continue
                if basis == "Z" and (code != "bb144" or p != 0.004):
                    continue
                shots = 4096
                if args.split == "test":
                    shots = {("bb144", 0.003): 65536, ("bb144", 0.002): 131072}.get(
                        (code, p), 32768
                    )
                path = args.output / f"{code}_{basis}_{p:.3f}.npz"
                model = build_model(code, p, basis)
                meta = model.save(path, split=args.split, shots=shots)
                print(_json({"file": path.name, "bytes": path.stat().st_size, **meta}), flush=True)
                count += 1
    if count == 0:
        parser.error("No matching study point")


if __name__ == "__main__":
    main()
