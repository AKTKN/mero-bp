"""Paired summaries for the serial / layered study. Never feed Test data into calibration."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from mero_bp.diagnostics import auroc, holm, mcnemar, risk_coverage

KEYS = ("code", "basis", "p", "distance", "rounds", "split")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def common(meta):
    return {k: meta["model"][k] for k in KEYS}


def ratio(a, b):
    return float(a / b) if b else math.nan


def wilson(k, n):
    z = 1.959963984540054
    f = k / n
    center = f + z * z / (2 * n)
    half = z * math.sqrt(f * (1 - f) / n + z * z / (4 * n * n))
    den = 1 + z * z / n
    return max(0, (center - half) / den), min(1, (center + half) / den)


def load_point(paths, split):
    """Require complete one-to-one coverage with identical science across all ranks."""
    ids, data, trials, records = [], [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(f["meta"].item())
            idx, rows = f["ids"], f["rows"]
            if meta["smoke"] or meta["mismatches"] or meta["model"]["split"] != split:
                raise ValueError("invalid or unintended run")
            if meta["verified"] != rows.size or meta["interventions_verified"] != 128 * len(
                f["h5"]
            ):
                raise ValueError("incomplete independent audit")
            if rows.shape != (len(idx), len(meta["arms"])):
                raise ValueError("result dimensions do not match manifest")
            if records:
                for key in (
                    "model",
                    "source",
                    "arms",
                    "binary_sha256",
                    "input_sha256",
                    "policy_sha256",
                    "schedules",
                    "parts",
                ):
                    if records[0][key] != meta[key]:
                        raise ValueError(f"rank identity mismatch ({key})")
            records.append({**meta, "output": path.name, "output_sha256": digest(path)})
            ids.append(idx)
            data.append(rows)
            trials.append(f["h5"])
    if sorted(m["part"] for m in records) != list(range(meta["parts"])):
        raise ValueError("missing or duplicate partition")
    idx = np.concatenate(ids)
    if not np.array_equal(np.sort(idx), np.arange(meta["model"]["shots"])):
        raise ValueError("shot omission or duplication")
    ordered = np.concatenate(data)[np.argsort(idx)]
    by_arm = {arm["name"]: r for arm, r in zip(meta["arms"], ordered.T)}
    if len(by_arm) != ordered.shape[1]:
        raise ValueError("duplicate arm")
    if np.any(ordered["mc"] != (~ordered["nc"] & ordered["obs_error"])):
        raise ValueError("wrong MC classification")
    return records, by_arm, np.concatenate(trials)


def summarize(meta, name, r, first_name, first):
    n = len(r)
    nc, mc = int(r["nc"].sum()), int(r["mc"].sum())
    f = nc + mc
    lower, upper = wilson(f, n)
    valid = first[~first["nc"]]
    first_wrong = first[first["mc"]]
    missed = r[r["nc"]]
    frozen = missed[~missed["solvable"]]
    wrong = r[r["mc"]]
    gate = valid["min_abs"] >= 1.5
    false_accept = (gate & valid["mc"]).sum()
    heavy = (wrong["cost_order"] > 0).sum()
    rds = meta["model"]["rounds"]
    return {
        **common(meta),
        "arm": name,
        "shots": n,
        "nc": nc,
        "mc": mc,
        "failed": f,
        "failure_rate": f / n,
        "ci95_lo": lower,
        "ci95_hi": upper,
        "per_round_failure": 1 - (1 - f / n) ** (1 / rds),
        "observable_mismatch": int(r["obs_error"].sum()),
        "per_round_observable_ler": 1 - (1 - r["obs_error"].mean()) ** (1 / rds),
        "mc_fraction": ratio(mc, f),
        "sweeps_mean": r["sweeps"].mean(),
        **{f"sweeps_p{q}": np.percentile(r["sweeps"], q) for q in (50, 95, 99)},
        "converged_sweeps_mean": ratio(valid["first_sweeps"].sum(), len(valid)),
        **{
            f"converged_sweeps_p{q}": np.percentile(valid["first_sweeps"], q)
            if len(valid)
            else math.nan
            for q in (50, 95, 99)
        },
        "depth_mean": r["depth"].mean(),
        "switched": int(r["switched"].sum()),
        "continued": int(r["continued"].sum()),
        "infeasible": len(frozen),
        "infeasible_fraction": ratio(len(frozen), nc),
        "solvable_nc": nc - len(frozen),
        "expanded_solvable_additional": int(frozen["expanded_solvable"].sum()),
        "nc_max_run_mean": ratio(missed["max_run"].sum(), nc),
        "nc_hist_mean": ratio(missed["hist"].sum(), nc),
        "mc_hist_mean": ratio(wrong["hist"].sum(), mc),
        "active_size_mean": ratio(missed["active_size"].sum(), nc),
        "outside_fraction": ratio(missed["outside_errors"].sum(), missed["residual_errors"].sum()),
        "boundary_fraction": ratio(
            missed["boundary_errors"].sum(), missed["residual_errors"].sum()
        ),
        "boundary_present_given_infeasible": ratio(
            (frozen["boundary_errors"] > 0).sum(), len(frozen)
        ),
        "expanded_solvable_given_infeasible": ratio(frozen["expanded_solvable"].sum(), len(frozen)),
        "higher_mc": int(heavy),
        "higher_fraction": ratio(heavy, mc),
        "lower_or_equal_mc": int(mc - heavy),
        "lower_or_equal_fraction": ratio(mc - heavy, mc),
        "equal_mc": int((wrong["cost_order"] == 0).sum()),
        "raw_higher_mc": int((wrong["raw_cost_order"] > 0).sum()),
        "first_arm": first_name,
        "first_mc": len(first_wrong),
        "min_abs_auroc": auroc(valid["mc"], -valid["min_abs"]),
        "dynamic_auroc": auroc(valid["mc"], valid["score"]),
        "min_abs_mc_median": np.median(first_wrong["min_abs"]) if len(first_wrong) else math.nan,
        **{
            f"min_abs_p{q}": np.percentile(valid["min_abs"], q) if len(valid) else math.nan
            for q in (5, 50, 95)
        },
        "gate_accepted": int(gate.sum()),
        "gate_mc": int(false_accept),
        "gate_mc_fraction": ratio(false_accept, len(first_wrong)),
        "gate_risk": ratio(false_accept, gate.sum()),
        "gate_escalation": 1 - gate.sum() / n,
        "gate_valid_coverage": ratio(gate.sum(), len(valid)),
    }


def curves(meta, name, data):
    valid = data[~data["nc"]]
    if not len(valid):
        return
    for label, score in (("minus_min_abs", -valid["min_abs"]), ("dynamic", valid["score"])):
        cuts, cov, risk = risk_coverage(valid["mc"], score)
        # Evaluate the complete tied curve, store the closest observed coverage up to
        # each requested level. The fixed Stage-1 threshold is tabulated separately.
        wanted = np.r_[np.arange(0.05, 1, 0.05), 0.97, 0.98, 0.99, 0.995, 1.0]
        idx = np.unique(np.searchsorted(cov, wanted, side="right") - 1)
        for i in idx[idx >= 0]:
            yield {
                **common(meta),
                "arm": name,
                "score": label,
                "max_risk_score": cuts[i],
                "coverage_valid": cov[i],
                "coverage_all": cov[i] * len(valid) / len(data),
                "risk": risk[i],
            }


def pairs(meta, rows):
    tests = []
    fail = {k: r["nc"] | r["mc"] for k, r in rows.items()}
    for a, b in itertools.combinations(fail, 2):
        saved, lost, p = mcnemar(fail[a], fail[b])
        tests.append(
            {
                **common(meta),
                "before": a,
                "after": b,
                "rescued": saved,
                "worsened": lost,
                "delta_failures": lost - saved,
                "p_exact": p,
                "nc_to_success": int((rows[a]["nc"] & ~fail[b]).sum()),
                "mc_to_success": int((rows[a]["mc"] & ~fail[b]).sum()),
                "nc_to_mc": int((rows[a]["nc"] & rows[b]["mc"]).sum()),
            }
        )
    for row, p in zip(tests, holm([v["p_exact"] for v in tests])):
        yield {**row, "p_holm": p}


def intervention(meta, rows, data):
    if meta["model"]["basis"] != "X":
        return
    ids = np.flatnonzero(rows["greedy_adaptive"]["mc"])
    for name, structure in meta["schedules"].items():
        if not name.startswith("k") and name not in (
            "serial",
            "greedy",
            "wavefront",
            "even_first",
            "split_greedy",
        ):
            continue
        d = data[data["plan"] == name]
        if not np.array_equal(np.sort(d["shot"]), ids):
            raise ValueError("H5 cohort is incomplete")
        yield {
            **common(meta),
            "plan": name,
            **structure,
            "mc": len(d),
            "stuck": int(d["stuck"].sum()),
            "hit": int(d["hit"].sum()),
            "stuck_rate": ratio(d["stuck"].sum(), len(d)),
            "hit_rate": ratio(d["hit"].sum(), len(d)),
            "same_occupancy": ratio(d["same_steps"].sum(), len(d) * 128),
            "invalid_occupancy": ratio(d["invalid_steps"].sum(), len(d) * 128),
        }


def write_csv(path, records):
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow(
                {
                    k: ("" if math.isnan(v) else format(v, ".10g")) if isinstance(v, float) else v
                    for k, v in row.items()
                }
            )


def complement(meta, rows):
    for name, target, switched in (
        ("greedy", "timeblock", "greedy_switch"),
        ("serial", "greedy", "serial_switch"),
        ("timeblock", "greedy", "timeblock_switch"),
        ("timeblock_pulse", "serial_pulse", "v2_nc"),
        ("timeblock_pulse", "serial_pulse", "v2"),
    ):
        if not {name, switched, target} <= rows.keys():
            continue
        nc = rows[name]["nc"]
        independent = nc & ~(rows[target]["nc"] | rows[target]["mc"])
        success = ~(rows[switched]["nc"] | rows[switched]["mc"])
        yield {
            **common(meta),
            "source": name,
            "arm": switched,
            "target": target,
            "nc": nc.sum(),
            "complement": independent.sum(),
            "captured": (independent & success).sum(),
            "captured_fraction": ratio((independent & success).sum(), independent.sum()),
            "saved_nc": (nc & success).sum(),
            "lost_success": ((~(nc | rows[name]["mc"])) & ~success).sum(),
            "became_mc": (nc & rows[switched]["mc"]).sum(),
        }


def shared_cohort(meta, data):
    """Count a shot once even if several counterfactual continuations reach truth."""
    if meta["model"]["basis"] != "X":
        return
    hits = set(data["shot"][data["hit"]].tolist())
    ids = set(data["shot"].tolist())
    same = data[data["plan"] == "greedy"]
    baseline = set(same["shot"][same["hit"]].tolist())
    changed = data[data["plan"] != "greedy"]
    switched = set(changed["shot"][changed["hit"]].tolist())
    yield {
        **common(meta),
        "first_mc": len(ids),
        "greedy_hit": len(baseline),
        "switched_hit": len(switched),
        "switched_only_hit": len(switched - baseline),
        "any_hit": len(hits),
        "any_hit_rate": ratio(len(hits), len(ids)),
        "no_plan_hit": len(ids - hits),
        "stuck_all": len(ids - set(data["shot"][~data["stuck"]].tolist())),
    }


def h5_contrasts(meta, data):
    if len(data) == 0:
        return
    plans = {
        name: np.sort(data[data["plan"] == name], order="shot") for name in np.unique(data["plan"])
    }
    pure = sorted(
        (k for k in plans if k.endswith("_mix0")), key=lambda k: meta["schedules"][k]["layers"]
    )
    pairs = [("greedy", k) for k in ("split_greedy", "serial", "wavefront", pure[0]) if k in plans]
    if "even_first" in plans:
        pairs.extend([(pure[0], "even_first"), ("split_greedy", pure[0])])
    pairs.extend((pure[0], k) for k in pure[1:])
    for baseline in pure:
        pairs.extend((baseline, k) for k in plans if k.startswith(baseline[:-1]) and k != baseline)
    comparisons = []
    for before, after in pairs:
        a, b = plans[before], plans[after]
        if not np.array_equal(a["shot"], b["shot"]):
            raise ValueError("unpaired trajectory intervention")
        if after == "split_greedy":
            for field in ("stuck", "hit", "first_hit", "invalid_steps", "same_steps"):
                if not np.array_equal(a[field], b[field]):
                    raise ValueError("subdividing commuting rows changed the trajectory")
        for metric in ("stuck", "hit"):
            down, up, p = mcnemar(a[metric], b[metric])
            comparisons.append(
                {
                    **common(meta),
                    "before": before,
                    "after": after,
                    "metric": metric,
                    "cohort": len(a),
                    "decreased": down,
                    "increased": up,
                    "delta_rate": (up - down) / len(a),
                    "p_exact": p,
                }
            )
    for row, p in zip(comparisons, holm([r["p_exact"] for r in comparisons])):
        yield {**row, "p_holm": p}


def first_pass(meta, name, rows):
    if name in ("v2", "v2_top1", "v2_top5", "v2_hold"):
        reference = "v2_nc"
    elif name == "v2_mc":
        reference = next(a["schedule"] for a in meta["arms"] if a["name"] == name) + "_pulse"
    else:
        return name
    for k in ("score", "first_sweeps", "nc", "switched"):
        if not np.array_equal(rows[name][k], rows[reference][k]):
            raise ValueError(
                f"first-valid trajectory differs from its paired control ({name}, {k})"
            )
    return reference


def alternatives(meta, rows):
    """A paired oracle bound for schedule changes, with the same memory mechanism."""
    for suffix in ("", "_adaptive", "_pulse"):
        family = [s + suffix for s in ("greedy", "serial", "timeblock")]
        available = [s for s in family if s in rows]
        if len(available) != 3:
            continue
        success = np.logical_or.reduce([~(rows[s]["mc"] | rows[s]["nc"]) for s in available])
        for name in available + (["v2_nc", "v2"] if suffix == "_pulse" and "v2" in rows else []):
            row = rows[name]
            nc, mc = row["nc"], row["mc"]
            yield {
                **common(meta),
                "arm": name,
                "alternatives": " ".join(available),
                "nc": nc.sum(),
                "nc_recoverable": (success & nc).sum(),
                "nc_solvable_recoverable": (success & nc & row["solvable"]).sum(),
                "nc_infeasible_recoverable": (success & nc & ~row["solvable"]).sum(),
                "mc": mc.sum(),
                "mc_recoverable": (success & mc).sum(),
                "mc_higher_recoverable": (success & mc & (row["cost_order"] > 0)).sum(),
                "mc_lower_or_equal_recoverable": (success & mc & (row["cost_order"] <= 0)).sum(),
                "remaining": ((nc | mc) & ~success).sum(),
            }


def postselection(meta, rows):
    """Separate classifier recall, relabeling, and actual work on flagged valid rows."""
    for name, r in rows.items():
        reference = first_pass(meta, name, rows)
        if name == reference:
            continue
        first = rows[reference]
        mask = r["continued"]
        diff = r["sweeps"].astype(int) - first["sweeps"]
        if (
            np.any(mask & first["nc"])
            or np.any((diff < 0) | (diff > 128))
            or np.any((diff > 0) != mask)
            or np.any(r["cost"] > first["cost"])
            or np.any((first["mc"] != r["mc"]) & (first["cost"] == r["cost"]))
            or (name == "v2_hold" and np.any(diff[mask] != 128))
        ):
            raise ValueError("continuation violates cost, identity or budget contract")
        yield {
            **common(meta),
            "arm": name,
            "initial": reference,
            "valid": int((~first["nc"]).sum()),
            "flagged": int(mask.sum()),
            "first_mc": int(first["mc"].sum()),
            "flagged_mc": int((mask & first["mc"]).sum()),
            "mc_recall": ratio((mask & first["mc"]).sum(), first["mc"].sum()),
            "lower_cost": int((r["cost"] < first["cost"]).sum()),
            "rescued": int((first["mc"] & ~r["mc"]).sum()),
            "worsened": int((~first["mc"] & r["mc"]).sum()),
            "stopped_early": int((mask & (diff < 128)).sum()),
            "extra_sweeps": int(diff.sum()),
            "saved_sweeps": int((128 - diff[mask]).sum()),
        }


def tables(root, dest, split):
    dest.mkdir(parents=True, exist_ok=True)
    outputs = {
        k: []
        for k in (
            "metrics",
            "pairs",
            "risk",
            "h5",
            "h5_pairs",
            "h5_cohort",
            "switch",
            "schedules",
            "audit",
            "alternatives",
            "postselection",
        )
    }
    provenance = []
    points = {}
    for path in sorted(root.glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            info = json.loads(archive["meta"].item())
        key = tuple(common(info).values())
        points.setdefault(key, []).append(path)
    if not points:
        raise ValueError("no result files")
    for paths in points.values():
        records, rows, h5 = load_point(paths, split)
        meta = records[0]
        provenance.extend(records)
        outputs["h5_pairs"].extend(h5_contrasts(meta, h5))
        outputs["h5_cohort"].extend(shared_cohort(meta, h5))
        outputs["pairs"].extend(pairs(meta, rows))
        for name, data in rows.items():
            reference = first_pass(meta, name, rows)
            outputs["metrics"].append(summarize(meta, name, data, reference, rows[reference]))
            outputs["risk"].extend(curves(meta, name, rows[reference]))
        outputs["switch"].extend(complement(meta, rows))
        outputs["postselection"].extend(postselection(meta, rows))
        outputs["alternatives"].extend(alternatives(meta, rows))
        outputs["h5"].extend(intervention(meta, rows, h5))
        outputs["schedules"].extend(
            {**common(meta), "schedule": k, **v} for k, v in meta["schedules"].items()
        )
        for rec in records:
            outputs["audit"].append(
                {
                    **common(rec),
                    "file": rec["output"],
                    **{
                        k: rec[k]
                        for k in (
                            "part",
                            "verified",
                            "interventions_verified",
                            "mismatches",
                            "source",
                            "binary_sha256",
                            "input_sha256",
                            "output_sha256",
                            "worker_rss_kib",
                            "elapsed_s",
                        )
                    },
                    "root_seed": rec["model"]["root_seed"],
                    "sample_set_id": rec["model"]["sample_set_id"],
                    "model_hash": rec["model"]["model_hash"],
                }
            )
    for key, rows in outputs.items():
        write_csv(dest / f"{key}.csv", rows)
    print(
        split,
        "points",
        len(points),
        "verified",
        sum(r["verified"] for r in provenance),
        "continuations",
        sum(r["interventions_verified"] for r in provenance),
        flush=True,
    )
    # Private execution metadata includes local paths. Publish hashes, versions and
    # portable commands instead of disclosing the account or host.
    (dest / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--split", required=True, choices=["dev", "test"])
    options = parser.parse_args()
    tables(options.root, options.dest, options.split)
