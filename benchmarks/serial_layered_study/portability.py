"""Check every frozen gate decision against the original Dev scoring implementation."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from analyze import digest, load_point
from freeze import switched_arm
from mero_bp.study import Metrics, risk
from models import BLOCK, load_model, sample_block
from run import prepare, verify

STATE = None


def audit_block(block):
    model, rows, entry = STATE
    arm, d, base, alt, _ = entry
    s, o, _ = sample_block(model, "dev", block)
    compared = []
    for i, syndrome in enumerate(s):
        j = block * BLOCK + i
        saved = rows[j]
        if saved["sweeps"] > 128:
            out = d.decode(syndrome, j, base, arm.policy, alt)
            verify(model, syndrome, o[i], d)
            if not out.first.valid:
                continue
            metrics = out.first
        else:
            metrics = Metrics(
                True,
                int(saved["sweeps"]),
                int(saved["depth"]),
                float(saved["cost"]),
                float(saved["min_abs"]),
                int(saved["hist"]),
            )
        w = max(1, int(syndrome.sum()))
        old = (
            metrics.cost / (6 * w)
            + np.log1p(metrics.iterations) / 3
            + np.log1p(metrics.hist / w) / 2
        )
        if saved["sweeps"] <= 128 and old != saved["score"]:
            raise ValueError("use the original local NumPy host for this audit")
        compared.append((old, risk(metrics, w)))
    return compared


def main(args):
    global STATE
    frozen = json.loads(args.design.read_text())
    design = frozen["source"]
    with args.dest.open("x") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "point",
                "valid",
                "changed_score",
                "max_absolute_change",
                "top1_changed",
                "top2_changed",
                "top5_changed",
            ]
        )
        for name, checksum in frozen["dev_results_sha256"].items():
            path = args.results / (name + ".npz")
            if digest(path) != checksum:
                raise ValueError("Dev result changed")
            records, rows, _ = load_point([path], "dev")
            model = load_model(args.samples / (name + ".npz"))
            if model.meta != records[0]["model"]:
                raise ValueError("Dev identity mismatch")
            entries, _ = prepare(model, [switched_arm(design)], False, False)
            STATE = (model, rows[design + "_pulse"], entries[0])
            with mp.get_context("fork").Pool(args.workers) as pool:
                old, new = np.concatenate(pool.map(audit_block, range(4096 // BLOCK))).T
            if len(old) != 4096 - frozen["dev_nc_ablation"][name][design]["nc"]:
                raise ValueError("valid status mismatch")
            thresholds = frozen["thresholds"][model.meta["code"]]
            changes = [
                int(((old >= thresholds[q]) != (new >= thresholds[q])).sum())
                for q in ("1", "2", "5")
            ]
            record = [name, len(old), int((old != new).sum()), max(abs(old - new)), *changes]
            writer.writerow(record)
            print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("samples", "results", "design", "dest"):
        parser.add_argument(label, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    main(parser.parse_args())
