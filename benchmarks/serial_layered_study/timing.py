"""One pinned, single-thread worker per measured method. Audit outside the timer."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
from mero_bp import _core
from models import BLOCK, load_model, sample_block
from protocol import controls
from run import prepare, sha, verify

STATE = None
WARMUP = 16


def physical_cores():
    # Never use both hardware threads of one core at once.
    siblings = {}
    for i in sorted(os.sched_getaffinity(0)):
        topo = Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list")
        key = topo.read_text().strip() if topo.is_file() else str(i)
        siblings.setdefault(key, i)
    return list(siblings.values())


def timed(task):
    index, cpu = task
    model, entries, count = STATE
    os.sched_setaffinity(0, {cpu})
    if os.sched_getaffinity(0) != {cpu}:
        raise RuntimeError("failed to pin worker")
    arm, decoder, base, alternate, _ = entries[index]
    first, _, _ = sample_block(model, model.meta["split"], 0)
    for i in range(WARMUP):
        decoder.decode(first[i], i, base, arm.policy, alternate)
    result = np.zeros(
        count, dtype=[("ns", "u8"), ("depth", "u4"), ("sweeps", "u2"), ("nc", "?"), ("mc", "?")]
    )
    for block in range((count + BLOCK - 1) // BLOCK):
        s, o, _ = sample_block(model, model.meta["split"], block)
        for i in range(min(BLOCK, count - block * BLOCK)):
            j = block * BLOCK + i
            t = time.process_time_ns()
            outcome = decoder.decode(s[i], j, base, arm.policy, alternate)
            elapsed = time.process_time_ns() - t
            _, _, wrong = verify(model, s[i], o[i], decoder)
            valid = decoder.metrics().valid
            result[j] = (elapsed, outcome.depth, outcome.sweeps, not valid, valid and wrong)
    return arm.name, cpu, result


def execute(args):
    global STATE
    model = load_model(args.input)
    if args.smoke:
        arms = controls(model.meta["code"])[:3]
        count = 32
    else:
        from freeze import test_arms

        arms = test_arms(model.meta, args.freeze)
        count = 1024
    entries, _ = prepare(model, arms, False, diagnostic=False)
    STATE = (model, entries, count)
    cpus = physical_cores()
    size = min(len(arms), len(cpus) - 1, args.workers)
    if size < 1:
        raise ValueError("reserve one core for the coordinator")
    results = {}
    pins = {}
    # Each group finishes before any of its cores can be reused.
    with mp.get_context("fork").Pool(size) as pool:
        for offset in range(0, len(arms), size):
            tasks = list(zip(range(offset, len(arms)), cpus[1 : size + 1]))
            for name, cpu, rows in pool.map(timed, tasks, chunksize=1):
                results[name] = rows
                pins[name] = cpu
    meta = {
        "model": model.meta,
        "revision": args.revision,
        "cpu": pins,
        "warmup": WARMUP,
        "count": count,
        "host": platform.node(),
        "command": sys.argv,
        "workers": size,
        "input_sha256": sha(args.input),
        "binary_sha256": sha(_core.__file__),
        "policy_sha256": sha(args.freeze) if not args.smoke else None,
        "verified": len(arms) * count,
        "mismatches": 0,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, meta=np.array(json.dumps(meta, sort_keys=True)), **results)
    print("timed", len(arms), "methods", count, "shots each", size, "cores", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--freeze", type=Path)
    execute(parser.parse_args())
