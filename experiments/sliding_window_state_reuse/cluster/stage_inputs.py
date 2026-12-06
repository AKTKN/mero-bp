"""Build the local transfer bundle after the sliding-window coordinator exits."""

from __future__ import annotations

import argparse
import fcntl
import math
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import driver
from mero_bp_sliding_ablation import _sliding_native as native
from mero_bp_sliding_ablation import runner

FILES = ("manifest.json", "completion_ledger.json", "resource_summary.json")


def archive_checkpoint(outputs, target, main_used):
    with tarfile.open(target, mode="x", format=tarfile.PAX_FORMAT) as output:
        gate = outputs / "validation_gate.json"
        output.add(gate, arcname=gate.name, recursive=False)
        for stage in ("main", "smoke", "pilot"):
            stage_dir = outputs / stage
            if not stage_dir.is_dir():
                continue
            manifest = runner.read_json(stage_dir / "manifest.json")
            shards = stage_dir / "shards"
            used = main_used if stage == "main" else runner.committed_shards(shards, manifest)
            for filename in FILES:
                f = stage_dir / filename
                output.add(f, arcname=f.relative_to(outputs), recursive=False)
            for block in sorted(used):
                path = shards / f"{block * runner.BLOCK:09d}"
                for filename in (runner.ENDPOINT, runner.HISTOGRAM, "receipt.json"):
                    f = path / filename
                    output.add(f, arcname=f.relative_to(outputs), recursive=False)


def create(root, outputs, inputs):
    # An exclusive writer lease proves the local coordinator is no longer
    # publishing blocks. Never containerize a moving ledger.
    with (outputs / ".writer.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = runner.read_json(outputs / "main/manifest.json")
        ledger = runner.read_json(outputs / "main/completion_ledger.json")
        used = runner.committed_shards(outputs / "main/shards", frozen)
        observed = [[row["start"], row["stop"]] for _, row in sorted(used.items())]
        if observed != ledger["ranges"] or sum(last - first for first, last in observed) != ledger["completed_shots"]:
            raise ValueError("paused checkpoint and physical shard coverage disagree")
        doc, study = runner.stage_models(root, "main", 32)
        if doc != frozen:
            raise ValueError("current WSL scientific installation differs from the original main run")
        llr = np.fromiter(
            (math.log((1.0 - value) / value) for value in map(float, study.profile.priors)),
            dtype=np.float64, count=len(study.profile.priors),
        )
        if driver.digest_bytes(llr) != frozen["identity"]["physical_llr_sha256"]:
            raise ValueError("calculated LLR bytes disagree with the original main run")
        inputs.mkdir(parents=True, exist_ok=False)
        np.save(inputs / "frozen_llr.npy", llr, allow_pickle=False)
        target = inputs / "checkpoint.tar"
        archive_checkpoint(outputs, target, used)
        # Samples include a terminal source block and unseen IDs. The
        # endpoints are read from existing rows, without more local decoding.
        sample_blocks = (0, 19, 39, 204, 614, 781)
        samples = []
        for index in sample_blocks:
            b = study.samplers.block(index)
            samples.append({
                "block": index, "range": [b.shot_start, b.shot_stop],
                "detector_sha256": driver.digest_bytes(b.packed_detectors),
                "truth_sha256": driver.digest_bytes(b.actual_obs_value),
            })
        shots = []
        columns = ["shot_id", "configuration", "decoder_family", "transfer_mode", *native.SHOT_FIELDS]
        for shot_id in (0, 5119, 52279):
            start = shot_id // runner.BLOCK * runner.BLOCK
            shard = outputs / "main/shards" / f"{start:09d}" / runner.ENDPOINT
            table = pq.read_table(shard, columns=columns, filters=[("shot_id", "=", shot_id)], use_threads=False)
            if table.num_rows != len(frozen["arms"]):
                raise ValueError("native replay witness is missing a paired arm")
            shots.append({
                "shot_id": shot_id, "native_fields": {
                    f"{row['configuration']}/{row['decoder_family']}/{row['transfer_mode']}":
                    [row[k] for k in native.SHOT_FIELDS] for row in table.to_pylist()
                },
            })
        evidence = {
            "schema_version": 1,
            "checkpoint": {
                "sha256": runner.file_digest(target),
                "size_bytes": target.stat().st_size,
                "manifest_sha256": runner.file_digest(outputs / "main/manifest.json"),
                "common_prefix": ledger["common_prefix"],
                "ranges": observed,
                "completed_shots": ledger["completed_shots"],
                "completed_decoder_streams": ledger["completed_decoder_streams"],
                "local_resource_summary": runner.read_json(outputs / "main/resource_summary.json"),
            },
            "native_sha256": frozen["identity"]["native_sha256"],
            "simulator_source_sha256": driver.sim_source_digest(),
            "stim": driver.stim_identity(),
            "frozen_llr_file_sha256": runner.file_digest(inputs / "frozen_llr.npy"),
            "validation_gate_sha256": runner.file_digest(outputs / "validation_gate.json"),
            "sample_blocks": samples,
            "endpoint_shots": shots,
        }
        runner.write_json(inputs / "stage_manifest.json", evidence)
        print(f"Staged {ledger['completed_shots']:,} physical shots, {ledger['completed_decoder_streams']:,} decoder rows",
              flush=True)
        return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "outputs", "inputs"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    create(args.root.resolve(), args.outputs.resolve(), args.inputs.resolve())
