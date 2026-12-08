"""Validate exact BB144 grouped/standalone, historical Relay and checkpoint replay."""
from argparse import ArgumentParser
import json
from pathlib import Path
import resource
import time

import numpy as np
from relay_bp import RelayDecoderF64

import campaign

FIELDS = ("shot_id", "outcome", "iterations", "depth", "logical_error", "converged", "convergence_stage")


def load_run(path):
    columns = {key: [] for key in FIELDS}
    diagnostics = []
    for file in sorted((path / "shards").glob("*/*.npz")):
        with np.load(file, allow_pickle=False) as batch:
            for key in columns:
                columns[key].append(batch[key])
            diagnostics.extend(json.loads(batch["diagnostics_json"].item()))
    arrays = {key: np.concatenate(values) for key, values in columns.items()}
    order = np.argsort(arrays["shot_id"])
    return {key: value[order] for key, value in arrays.items()}, diagnostics


def validate_standalone(previous, build, reference, arrays):
    manifest = campaign.read_run(previous, build, reference)
    campaign.initialize_worker(previous, build, manifest)
    _, h, o, decoder, config = campaign.STATE
    _, _, _, _, priors = campaign.prepared_inputs(previous / "prepared")
    previous_config, _, _ = campaign.reference_manifest(previous, config)
    relay_options = dict(previous_config["config"]["relay_bp_1"])
    relay_options["gamma_dist_interval"] = tuple(relay_options["gamma_dist_interval"])
    relay = RelayDecoderF64(h, priors, **relay_options)
    early = (arrays["iterations"] <= 60) & arrays["converged"]
    prior_col = previous_config["decoders"].index("DENSE-U")
    for path in sorted((previous / "production" / "shards").glob("*/*.npz")):
        if int(path.stem.split("-")[0]) >= manifest["shots"]:
            continue
        with np.load(path, allow_pickle=False) as chunk:
            ids = chunk["shot_id"]
            size = int(np.count_nonzero(ids < manifest["shots"]))
            ids = ids[:size]
            prior_iters = chunk["iterations"][:size, prior_col]
            prior_outcomes = chunk["outcome"][:size, prior_col]
            prior_early = (prior_outcomes < 2) & (prior_iters <= 60)
            np.testing.assert_array_equal(prior_early, early[ids, 0])
            early_ids = ids[prior_early]
            np.testing.assert_array_equal(prior_iters[prior_early], arrays["iterations"][early_ids, 0])
            np.testing.assert_array_equal(prior_outcomes[prior_early], arrays["outcome"][early_ids, 0])
    # A stratified check includes early stops and up to twelve hard shots from each prefix.
    hard = np.flatnonzero(~early[:, 0] | ~early[:, 6])
    selected = np.union1d(np.arange(24), hard[:24])
    selected = np.union1d(selected, np.argmax(arrays["iterations"], axis=0))
    with np.load(reference / "baseline.npz", allow_pickle=False) as baseline:
        reference_iters, reference_outcomes = baseline["iterations"], baseline["outcome"]
    root_seed = config["decoder"]["rng_root_seed"]
    for shot_index in selected:
        shot, syndrome, truth = next(campaign.sample_rows(int(shot_index), int(shot_index) + 1))
        rng = campaign.seeds(shot, root_seed)
        grouped = decoder.decode_group(syndrome, *rng, True)
        for index, original in enumerate(grouped):
            standalone = decoder.decode(syndrome, *rng, index, True)
            if not campaign.same_result(original, standalone) or original[4] != standalone[4]:
                raise ValueError(f"Shared prefix mismatch on {shot}/{campaign.ARMS[index]}")
            verdict, _ = campaign.classify(standalone[0], standalone[1], syndrome, truth, h, o)
            if (standalone[2], standalone[3], verdict) != (
                arrays["iterations"][shot, index], arrays["depth"][shot, index], arrays["outcome"][shot, index],
            ):
                raise ValueError("Checkpoint content differs from standalone decoding")
        base = relay.decode_detailed(syndrome)
        verdict, _ = campaign.classify(np.asarray(base.decoding, dtype=np.uint8), base.success, syndrome, truth, h, o)
        if (base.iterations, verdict) != (reference_iters[shot], reference_outcomes[shot]):
            raise ValueError("Historical Relay row differs from exact physical replay")
    if max(arrays["iterations"][:, [5, 11, 12]].max(axis=0)) < 121:
        raise ValueError("Smoke lacks a BB144 shot reaching the local layered-to-serial switch")
    for start, stop in ((0, 6), (6, 13)):
        prefix = early[:, start:stop]
        np.testing.assert_array_equal(prefix, np.broadcast_to(prefix[:, :1], prefix.shape))
    return int(len(selected)), early[:, [0, 6]].sum(axis=0).tolist()


def smoke(previous, build, output, shots, workers):
    output.mkdir(parents=True)
    before = time.monotonic()
    reference, segmented = output / "reference", output / "resumed"
    campaign.init_run(previous, build, reference, shots, 24)
    campaign.execute(previous, build, reference, workers=1, rank=0, nodes=1)
    campaign.init_run(previous, build, segmented, shots, 16)
    campaign.execute(previous, build, segmented, workers=workers, rank=0, nodes=2)
    checkpoint_times = {p: p.stat().st_mtime_ns for p in segmented.glob("shards/*/*.npz")}
    campaign.execute(previous, build, segmented, workers=workers, rank=0, nodes=2)
    if not checkpoint_times or any(p.stat().st_mtime_ns != timestamp for p, timestamp in checkpoint_times.items()):
        raise ValueError("Resume modified an existing checkpoint")
    campaign.execute(previous, build, segmented, workers=workers, rank=1, nodes=2)
    a, diag_a = load_run(reference)
    b, diag_b = load_run(segmented)
    for field in FIELDS:
        np.testing.assert_array_equal(a[field], b[field])
    np.testing.assert_array_equal(a["shot_id"], np.arange(shots, dtype=np.uint64))
    ordered = lambda data: sorted(data, key=lambda record: (record["shot_id"], record["decoder"]))
    if ordered(diag_a) != ordered(diag_b):
        raise ValueError("Diagnostics differ with execution order")
    standalone_shots, early = validate_standalone(previous, build, reference, a)
    campaign.time_standalone(previous, build, segmented, 32)
    result = {
        "shots": shots, "decoder_rows": shots * len(campaign.ARMS),
        "standalone_matched_shots": standalone_shots, "baseline_replay_matches": standalone_shots,
        "early_stop_counts_ms_and_pdm": early, "diagnostic_records": len(diag_b),
        "hybrid_switch_exercised": True, "max_sweeps": a["iterations"].max(axis=0).tolist(),
        "outcome_counts": {
            arm: np.bincount(a["outcome"][:, col], minlength=3).tolist()
            for col, arm in enumerate(campaign.ARMS)
        },
        "peak_worker_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "elapsed_seconds": time.monotonic() - before,
    }
    campaign.write_json(output / "validation.json", result)
    campaign.emit("smoke_complete", **result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for dest in ("previous", "build", "output"):
        parser.add_argument(dest, type=lambda path: Path(path).resolve())
    parser.add_argument("--shots", type=int, default=256)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    smoke(args.previous, args.build, args.output, args.shots, args.workers)
