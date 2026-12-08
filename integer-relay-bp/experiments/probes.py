"""Select and replay bounded diagnostics after point results are available."""
from collections import defaultdict
import csv
import gzip
import hashlib
import heapq
import json

import numpy as np

from campaign import EXECUTION
from run_benchmark import Worker, atomic_write


def rank(shot_id):
    seed = EXECUTION["diagnostic_seed"]
    material = f"{seed}/{shot_id}".encode()
    return int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "little")


def sampled(path, cap):
    """Take the lowest hash ranks within each outcome, using bounded heaps."""
    buckets = [[], [], []]
    for source in path.glob("chunk-*.npz"):
        with np.load(source, allow_pickle=False) as data:
            ids, outcome = data["shot_id"], data["outcome"]
        for status in range(3):
            bucket = buckets[status]
            # Hash only a bounded candidate rate in large correct-convergence cohorts.
            for idx in ids[outcome == status]:
                shot = int(idx)
                if status == 0 and shot % 127 != 0:
                    continue
                pair = -rank(shot), shot
                if len(bucket) < cap:
                    heapq.heappush(bucket, pair)
                elif pair > bucket[0]:
                    heapq.heapreplace(bucket, pair)
    return {shot: status for status, bucket in enumerate(buckets) for _, shot in bucket}


def matched(path):
    selected = defaultdict(dict)
    if path is not None:
        with path.open(newline="") as stream:
            # Replay both arms of each selected pair. Distinguish the
            # wrong-converged and nonconverged members of a broad category.
            groups = defaultdict(list)
            for row in csv.DictReader(stream):
                if row["reference"] == "FP-IBM" and row["candidate"].startswith("INT"):
                    key = (float(row["p"]), row["reference_code"], row["candidate_code"])
                    groups[key].append(row)
            for (p, _, _), rows in groups.items():
                chosen = min(rows, key=lambda row: (rank(int(row["shot_id"])), row["candidate"]))
                for arm in ("reference", "candidate"):
                    selected[(p, chosen[arm])][int(chosen["shot_id"])] = int(chosen[f"{arm}_code"])
    return selected


def run_probes(root, datasets, cohorts, output):
    matches = matched(cohorts)
    output.mkdir(parents=True, exist_ok=True)
    for manifest_path in sorted((root / "points").glob("*/*/manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        p, name = manifest["physical_error_rate"], manifest["configuration"]
        fmt = manifest["format"]
        if fmt["arithmetic"] == "existing":
            continue
        current = manifest_path.parent
        detail = matches.get((p, name), {})
        trajectories = set(detail)
        selected = sampled(current, EXECUTION["diagnostic_shot_limit"] // 3) | {
            shot: detail[shot] for shot in trajectories
        }
        if not selected:
            continue
        worker = Worker(datasets / str(p), manifest["dataset"], fmt, manifest["stop"])
        diagnostic_rows, traces = [], []
        for shot, outcome in sorted(selected.items()):
            syndromes, truth = next(worker.samples(shot, shot + 1))
            result = worker.decoder.diagnose(
                syndromes[0], shot, include_trajectory=shot in trajectories,
            )
            metrics = worker.evaluate(syndromes, truth, (
                np.asarray(result["correction"])[None, :], [result["iterations"]],
                [result["leg"]], [result["unsatisfied"]],
            ))
            if metrics["outcome"][0] != outcome:
                raise ValueError(f"Diagnostic replay changed the outcome for {name}/{shot}")
            diagnostic_rows.append({"shot_id": shot, "outcome": outcome, **result["diagnostics"]})
            if shot in trajectories:
                traces.append({"shot_id": shot, "outcome": outcome, "trajectory": result["trajectory"]})
        lines = b"".join((json.dumps(x, allow_nan=False) + "\n").encode() for x in diagnostic_rows)
        atomic_write(current / "diagnostic-annotated.jsonl", lambda stream: stream.write(lines))
        if traces:
            trace_bytes = b"".join((json.dumps(x, allow_nan=False) + "\n").encode() for x in traces)
            path = output / f"p{p}-{name}-trajectories.jsonl.gz"
            atomic_write(path, lambda stream: stream.write(gzip.compress(trace_bytes, mtime=0)))
