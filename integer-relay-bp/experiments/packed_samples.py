"""One offline packed physical cohort per rate, shared by all decoder arms."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from qec_decoder_sim.benchmark.models import SamplingIdentity
from qec_decoder_sim.benchmark.sampling import DemSampler, unpack_detectors

PRIMARY_END = 1_000_000


def sampler(dataset, model, budget):
    return DemSampler(
        (dataset / "raw.dem").read_text(), SamplingIdentity(**model["sampling_identity"]), budget,
    )


def packed_rows(block, part):
    return np.concatenate((
        block.packed_detectors[part],
        np.packbits(block.actual_obs_value[part], axis=1, bitorder="little"),
    ), axis=1)


def witness(dataset, model):
    # Compare the same seeded draws before sharing a cohort between hosts.
    source = sampler(dataset, model, 2048)
    return hashlib.sha256(b"".join(
        packed_rows(source.block(index), slice(None)).tobytes()
        for index in (0, 1, 7)
    )).hexdigest()


def publish(dataset, model, start, stop):
    directory = dataset / "samples"
    directory.mkdir(exist_ok=True)
    destination = directory / f"{start:012}-{stop:012}"
    if destination.is_dir():
        validate(destination, model["sample_set_id"], model["sample_witness_sha256"], verify_hash=True)
        return
    if witness(dataset, model) != model["sample_witness_sha256"]:
        raise ValueError(f"Stim sampled different bits from the reference host: {dataset}")
    source = sampler(dataset, model, stop)
    digest = hashlib.sha256()
    columns = (model["n_checks"] + 7) // 8 + (model["n_observables"] + 7) // 8
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=directory) as temporary:
        payload = Path(temporary) / "cohort"
        payload.mkdir()
        with (payload / "samples.bin").open("wb") as stream:
            for block, part in source.spans(start, stop):
                data = packed_rows(block, part).tobytes()
                stream.write(data)
                digest.update(data)
            stream.flush()
            os.fsync(stream.fileno())
        receipt = {
            "sample_set_id": model["sample_set_id"], "start": start, "stop": stop,
            "sample_witness_sha256": model["sample_witness_sha256"],
            "row_bytes": columns, "sha256": digest.hexdigest(),
        }
        with (payload / "receipt.json").open("w") as stream:
            json.dump(receipt, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.rename(payload, destination)
        except OSError:
            if not destination.is_dir():
                raise
        dir_fd = os.open(directory, os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    pinned = validate(destination, model["sample_set_id"], model["sample_witness_sha256"])
    if pinned != receipt:
        raise ValueError(f"Concurrent physical cohort publication disagreed at {destination}")


def validate(directory, sample_set_id, witness_sha256, verify_hash=False):
    receipt = json.loads((directory / "receipt.json").read_text())
    stream = directory / "samples.bin"
    start, stop = receipt["start"], receipt["stop"]
    if (receipt["sample_set_id"] != sample_set_id
            or receipt["sample_witness_sha256"] != witness_sha256
            or directory.name != f"{start:012}-{stop:012}"
            or stream.stat().st_size != (stop - start) * receipt["row_bytes"]):
        raise ValueError(f"Invalid physical cohort receipt: {directory}")
    if verify_hash:
        sha = hashlib.sha256()
        with stream.open("rb") as source:
            for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                sha.update(block)
        if sha.hexdigest() != receipt["sha256"]:
            raise ValueError(f"Physical cohort checksum mismatch: {directory}")
    return receipt


class PackedSamples:
    def __init__(self, dataset, sample, checks, observables, stop):
        self.checks = checks
        self.observables = observables
        self.detector_bytes = (checks + 7) // 8
        self.columns = self.detector_bytes + (observables + 7) // 8
        self.blocks = []
        expected = 0
        for path in sorted((dataset / "samples").glob("[0-9]*")):
            if expected >= stop:
                break
            item = validate(path, sample["sample_set_id"], sample["sample_witness_sha256"])
            start, end = item["start"], item["stop"]
            if start != expected or item["row_bytes"] != self.columns:
                raise ValueError(f"Gap, overlap or incorrect width in physical cohort: {path}")
            matrix = np.memmap(path / "samples.bin", mode="r", dtype=np.uint8,
                               shape=(end - start, self.columns))
            self.blocks.append((start, end, matrix))
            expected = end
        if expected < stop:
            raise ValueError(f"Physical cohort for {dataset} covers only {expected} of {stop} shots")

    def spans(self, start, stop):
        for low, high, data in self.blocks:
            left, right = max(start, low), min(stop, high)
            if left < right:
                rows = data[left - low:right - low]
                detectors = unpack_detectors(rows[:, :self.detector_bytes], self.checks)
                truth = np.unpackbits(
                    rows[:, self.detector_bytes:], axis=1, count=self.observables, bitorder="little",
                ).view(np.bool_)
                yield detectors.astype(np.uint8), truth
