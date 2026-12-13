"""Execute one paired physical point with one coordinator for durable output."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from mero_bp import _core
from mero_bp.diagnostics import ModelDiagnostics
from mero_bp.schedules import build_schedules, factorial, structure
from mero_bp.study import StudyDecoder
from models import BLOCK, load_model, sample_block, verify_truth
from protocol import controls

DTYPE = np.dtype(
    [
        ("nc", "?"),
        ("mc", "?"),
        ("obs_error", "?"),
        ("sweeps", "u2"),
        ("depth", "u4"),
        ("cost", "f8"),
        ("min_abs", "f8"),
        ("hist", "u4"),
        ("score", "f8"),
        ("first_sweeps", "u2"),
        ("switched", "?"),
        ("continued", "?"),
        ("solvable", "?"),
        ("expanded_solvable", "?"),
        ("active_size", "u4"),
        ("residual_errors", "u4"),
        ("outside_errors", "u4"),
        ("boundary_errors", "u4"),
        ("cost_order", "i1"),
        ("raw_cost_order", "i1"),
        ("max_run", "u2"),
    ]
)
H5 = np.dtype(
    [
        ("shot", "u4"),
        ("plan", "U24"),
        ("stuck", "?"),
        ("hit", "?"),
        ("first_hit", "u2"),
        ("same_steps", "u2"),
        ("invalid_steps", "u2"),
    ]
)
CONTEXT = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(model, arms, intervene, diagnostic=True):
    order = np.arange(model.H.shape[0])
    layers = {}
    if model.meta["code"] == "bb144":
        native = build_schedules(model.H, model.times)
        layers.update({k + "_native": native[k] for k in ("serial", "greedy", "timeblock")})
        order = order.reshape(13, 6, 12).transpose(0, 2, 1).ravel()
    h, t = model.H[order], model.times[order]
    plans = build_schedules(h, t)
    trials = []
    if intervene:
        from contrast import temporal_controls

        plans.update(factorial(h, t))
        plans.update(temporal_controls(plans["greedy"], plans["timeblock"], t))
        trials = ["greedy", "wavefront", "serial", "even_first", "split_greedy"] + [
            k for k in plans if k.startswith("k")
        ]
    layers.update(
        {k: [[int(order[i]) for i in layer] for layer in plan] for k, plan in plans.items()}
    )
    layers["flooding"] = []
    engines = {}
    entries = []
    for arm in arms:
        key = (arm.memory, arm.tilt, arm.clip, arm.ramp)
        if key not in engines:
            engines[key] = StudyDecoder(
                model.H,
                model.O,
                model.prior,
                memory=arm.memory,
                tilt=arm.tilt,
                clip=arm.clip,
                ramp=arm.ramp,
                diagnostics=diagnostic,
            )
        d = engines[key]
        base = d.plan(layers[arm.schedule], arm.order)
        alt = d.plan(layers[arm.alternate], "alternating") if arm.alternate else None
        branches = {
            k: d.plan(layers[k], "alternating") for k in trials if arm.name == "greedy_adaptive"
        }
        entries.append((arm, d, base, alt, branches))
    return entries, layers


def verify(model, s, o, decoder):
    """Independent CSR row scan for the returned correction, including NC and MC."""
    x, predicted = decoder.candidate()
    syndrome_match = np.array_equal((model.H @ x) & 1, s)
    logical = (model.O @ x) & 1
    if syndrome_match != decoder.metrics().valid or not np.array_equal(logical, predicted):
        raise ArithmeticError("independent parity audit disagrees with the decoder")
    return x, logical, not np.array_equal(logical, o)


def intervention(model, shot, s, o, decoder, plans, first_obs):
    source = decoder.snapshot()
    for name, plan in plans.items():
        decoder.restore(source)
        same = invalid = first_hit = 0
        for step in range(1, 129):
            state = decoder.run(plan, 1, False)
            _, obs, wrong = verify(model, s, o, decoder)
            invalid += int(not state.valid)
            same += int(state.valid and np.array_equal(obs, first_obs))
            if not first_hit and state.valid and not wrong:
                first_hit = step
        yield (shot, name, same == 128, bool(first_hit), first_hit, same, invalid)
    decoder.restore(source)


def evaluate(task):
    block, a, b = task
    model, entries, diagnostics = CONTEXT
    s, o, e = sample_block(model, model.meta["split"], block)
    verify_truth(model, s[a:b], o[a:b], e[a:b])
    result = np.zeros((b - a, len(entries)), dtype=DTYPE)
    trials = []
    for j, (arm, d, base, alt, branches) in enumerate(entries):
        for i in range(a, b):
            shot = block * BLOCK + i
            out = d.decode(s[i], shot, base, arm.policy, alt)
            state = d.metrics()
            hard, obs, wrong = verify(model, s[i], o[i], d)
            nc, mc = not state.valid, state.valid and wrong
            active, run = d.diagnostics()
            result[i - a, j] = (
                nc,
                mc,
                wrong,
                out.sweeps,
                out.depth,
                state.cost,
                state.min_abs,
                state.hist,
                out.score,
                out.first.iterations,
                out.switched,
                out.continued,
                False,
                False,
                0,
                0,
                0,
                0,
                0,
                0,
                int(run.max(initial=0)),
            )
            if nc or mc:
                detail = (
                    diagnostics.nc(s[i], hard, e[i], active) if nc else diagnostics.mc(hard, e[i])
                )
                for k in detail.keys() & set(DTYPE.names):
                    result[i - a, j][k] = detail[k]
            if mc and branches:
                trials.extend(intervention(model, shot, s[i], o[i], d, branches, obs))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return block * BLOCK + a, result, np.array(trials, dtype=H5), rss


def execute(args):
    global CONTEXT
    start = time.monotonic()
    model = load_model(args.input)
    dev = model.meta["split"] == "dev"
    if dev:
        arms = controls(model.meta["code"])
    else:
        from freeze import test_arms

        arms = test_arms(model.meta, args.freeze)
    total = min(32, model.meta["shots"]) if args.smoke else model.meta["shots"]
    if args.workers < 1 or (args.workers > 1 and args.workers + 1 > len(os.sched_getaffinity(0))):
        raise ValueError("worker count outside affinity")
    if args.part not in range(args.parts) or args.parts not in (1, 2):
        raise ValueError("invalid partition")
    dest = args.output
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        raise FileExistsError(dest)
    entries, layers = prepare(model, arms, model.meta["basis"] == "X")
    CONTEXT = (model, entries, ModelDiagnostics(model.H, model.O, model.prior))
    structures = {k: structure(model.H, model.times, v) for k, v in layers.items() if v}
    step = 8 if args.smoke else 32 if dev else 64
    tasks = [
        (i // BLOCK, i % BLOCK, i % BLOCK + min(step, total - i))
        for i in range(0, total, step)
        if (i // step) % args.parts == args.part
    ]
    ids = np.concatenate([np.arange(i * BLOCK + a, i * BLOCK + b) for i, a, b in tasks])
    results = np.empty((len(ids), len(entries)), dtype=DTYPE)
    h5 = []
    rss = completed = 0
    seen = set()
    print("start", args.input.stem, len(ids), len(entries), args.workers, flush=True)
    # Linux fork shares read-only archives and schedules. Each mutable decoder
    # belongs to a worker. Neither the engine nor BLAS creates its own pool.
    with mp.get_context("fork").Pool(args.workers) as pool:
        for index, (first, rows, trials, peak) in enumerate(
            pool.imap_unordered(evaluate, tasks), 1
        ):
            offset = ids.searchsorted(first)
            if first in seen or not np.array_equal(
                ids[offset : offset + len(rows)], np.arange(first, first + len(rows))
            ):
                raise RuntimeError("overlapping or unexpected range")
            seen.add(first)
            results[offset : offset + len(rows)] = rows
            completed += len(rows)
            rss = max(rss, peak)
            h5.append(trials)
            if index % max(1, len(tasks) // 8) == 0:
                print(
                    "verified",
                    completed,
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    "peak_worker_KiB",
                    rss,
                    flush=True,
                )
    if len(ids) != completed:
        raise RuntimeError("missing shot range")
    trials = np.sort(np.concatenate(h5), order=["shot", "plan"])
    meta = {
        "model": model.meta,
        "arms": [a.record() for a in arms],
        "schedules": structures,
        "verified": int(results.size),
        "interventions_verified": 128 * len(trials),
        "mismatches": 0,
        "worker_rss_kib": rss,
        "elapsed_s": time.monotonic() - start,
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "workers": args.workers,
        "source": args.revision,
        "decoder_seed": 2026120101,
        "binary_sha256": sha(_core.__file__),
        "command": sys.argv,
        "policy_sha256": sha(args.freeze) if not dev else None,
        "input_sha256": sha(args.input),
        "smoke": args.smoke,
        "part": args.part,
        "parts": args.parts,
    }
    tmp = dest.with_suffix(".partial")
    with tmp.open("xb") as stream:
        np.savez_compressed(
            stream,
            ids=ids,
            rows=results,
            h5=trials,
            meta=np.array(json.dumps(meta, sort_keys=True)),
        )
        stream.flush()
        os.fsync(stream.fileno())
    tmp.rename(dest)
    print(
        "complete",
        dest,
        "sha256",
        sha(dest),
        "checks",
        results.size + len(trials) * 128,
        "mismatches",
        0,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--revision", required=True)
    execute(parser.parse_args())
