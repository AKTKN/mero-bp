"""Dev-only policy selection and immutable Test protocol. No model fitting on Test."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
from analyze import digest, load_point
from mero_bp.study import Policy
from models import BLOCK, SEEDS, load_model, sample_block
from protocol import CAP, Arm, controls
from run import prepare, verify

TARGET = {"serial": "timeblock", "timeblock": "serial", "greedy": "timeblock"}
FRACTIONS = (1, 2, 5)
POINTS = {"bb144": [4], "bb72": [2, 3, 4], "gb102": [1, 2, 3]}
DATA = None


def key(code, p):
    return f"{code}_X_{p:.3f}"


def switched_arm(source):
    return Arm(
        "v2_nc",
        source,
        memory="pulse",
        alternate=TARGET[source],
        policy=Policy(cap=CAP, switch_at=128),
    )


def replay(task):
    """Only shots still invalid at sweep 128 can be affected by the NC policy."""
    j, rows = task
    model, entries = DATA
    arm, d, base, alt, _ = entries[j]
    block = -1
    results = []
    for idx in rows:
        i = int(idx)
        if i // BLOCK != block:
            block = i // BLOCK
            s, o, _ = sample_block(model, "dev", block)
        outcome = d.decode(s[i % BLOCK], i, base, arm.policy, alt)
        _, _, wrong = verify(model, s[i % BLOCK], o[i % BLOCK], d)
        if not outcome.switched or outcome.continued:
            raise RuntimeError("prefix mismatch")
        valid = outcome.first.valid
        results.append(
            (j, i, not valid, valid and wrong, outcome.score, outcome.depth, outcome.sweeps)
        )
    return results


def derive_point(data, result, workers):
    global DATA
    records, rows, _ = load_point([result], "dev")
    model = load_model(data)
    if (
        model.meta["split"] != "dev"
        or model.meta["shots"] != 4096
        or model.meta["root_seed"] != SEEDS["dev"]
        or digest(data) != records[0]["input_sha256"]
    ):
        raise ValueError("unexpected Dev sample")
    entries, _ = prepare(model, [switched_arm(k) for k in TARGET], False, diagnostic=False)
    DATA = (model, entries)
    raw = [rows[k + "_pulse"] for k in TARGET]
    changed = [r.copy() for r in raw]
    tasks = []
    for j, r in enumerate(raw):
        affected = np.flatnonzero(r["sweeps"] > 128)
        tasks.extend((j, affected[k : k + 8]) for k in range(0, len(affected), 8))
    if tasks:
        with mp.get_context("fork").Pool(workers) as pool:
            for batch in pool.imap_unordered(replay, tasks):
                for j, i, nc, mc, score, depth, sweeps in batch:
                    for field, value in zip(
                        ("nc", "mc", "score", "depth", "sweeps"), (nc, mc, score, depth, sweeps)
                    ):
                        changed[j][i][field] = value
    return {
        k: {
            "shots": len(r),
            "verified": int((a["sweeps"] > 128).sum()),
            "before": int((a["nc"] | a["mc"]).sum()),
            "nc": int(r["nc"].sum()),
            "mc": int(r["mc"].sum()),
            "depth": int(r["depth"].sum()),
            "scores": r["score"][~r["nc"]],
        }
        for k, a, r in zip(TARGET, raw, changed)
    }


def freeze(args):
    if not 0 < args.workers < len(os.sched_getaffinity(0)):
        raise ValueError("worker count outside CPU affinity")
    paths = [key(c, i / 1000) for c, rates in POINTS.items() for i in rates]
    points = {}
    hashes = {}
    deadline = time.monotonic() + args.wait_seconds
    # Evaluate completed Dev archives first. A file appears only after the
    # single owner has written and synced every matched row.
    paths.sort(key=lambda k: (not (args.results / (k + ".npz")).exists(), -int(k[-1])))
    for name in paths:
        path = args.results / (name + ".npz")
        while not path.is_file() and time.monotonic() < deadline:
            time.sleep(30)
        hashes[name] = digest(path)
        points[name] = derive_point(args.samples / (name + ".npz"), path, args.workers)
        print(name, [(k, v["nc"] + v["mc"]) for k, v in points[name].items()], flush=True)

    # Give each code family the same weight, each p the same weight within family.
    # Break exact ties by total scheduled depth. All Dev points have 4096 shots.
    def rank(s):
        mistakes = sum(
            sum(points[key(c, i / 1000)][s][m] for m in ("nc", "mc")) * (3 // len(rates))
            for c, rates in POINTS.items()
            for i in rates
        )
        return mistakes, sum(p[s]["depth"] for p in points.values())

    winner = min(TARGET, key=rank)
    thresholds = {}
    for code, rates in POINTS.items():
        scores = np.concatenate([points[key(code, i / 1000)][winner]["scores"] for i in rates])
        thresholds[code] = {
            str(q): float(np.quantile(scores, 1 - q / 100, method="higher")) for q in FRACTIONS
        }
    for p in points.values():
        for v in p.values():
            del v["scores"]
    final = {
        "design_version": 1,
        "source": winner,
        "target": TARGET[winner],
        "memory": "pulse",
        "cap": CAP,
        "switch_at": 128,
        "hold": 128,
        "primary_percent": 2,
        "seed": 2026120101,
        "dev_seed": SEEDS["dev"],
        "test_seed": SEEDS["test"],
        "thresholds": thresholds,
        "scores": {s: rank(s) for s in TARGET},
        "dev_results_sha256": hashes,
        "dev_nc_ablation": points,
    }
    with args.dest.open("x") as f:
        json.dump(final, f, indent=2, allow_nan=False, sort_keys=True)
        f.write("\n")
    print("frozen", winner, thresholds, digest(args.dest), flush=True)


def test_arms(meta, manifest):
    if meta["split"] != "test" or meta["root_seed"] != SEEDS["test"]:
        raise ValueError("test split required")
    design = json.loads(manifest.read_text())
    name = design["source"]
    alt = design["target"]
    if (
        design["dev_seed"] != SEEDS["dev"]
        or design["test_seed"] != SEEDS["test"]
        or alt != TARGET[name]
        or design["cap"] != CAP
        or design["primary_percent"] != 2
        or design["seed"] != 2026120101
        or design["switch_at"] != 128
        or design["hold"] != 128
        or design["memory"] != "pulse"
        or design["design_version"] != 1
    ):
        raise ValueError("incompatible frozen protocol")
    threshold = design["thresholds"][meta["code"]]
    arms = controls(meta["code"])
    if meta["code"] == "bb144" and (meta["p"] == 0.002 or meta["basis"] == "Z"):
        survivors = {
            "flooding",
            "flooding_adaptive",
            "serial",
            "greedy",
            "timeblock",
            "serial_adaptive",
            "greedy_adaptive",
            "timeblock_adaptive",
            "serial_pulse",
            "timeblock_pulse",
            "greedy_pulse",
            "greedy_random",
            "greedy_switch",
            "serial_weak",
            "wavefront",
        }
        arms = [a for a in arms if a.name in survivors]
    arms.append(switched_arm(name))
    for label, q, at, early in (
        ("v2", 2, 128, True),
        ("v2_top1", 1, 128, True),
        ("v2_top5", 5, 128, True),
        ("v2_hold", 2, 128, False),
        ("v2_mc", 2, None, True),
    ):
        arms.append(
            Arm(
                label,
                name,
                memory="pulse",
                alternate=alt,
                policy=Policy(
                    cap=CAP, switch_at=at, threshold=threshold[str(q)], hold=128, adaptive=early
                ),
            )
        )
    return arms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("samples", "results", "dest"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--wait-seconds", type=int, default=0)
    freeze(parser.parse_args())
