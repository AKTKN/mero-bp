"""Queue and monitor the pinned integer Relay-BP stage from a PBS login node."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import getpass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

PHASES = ("smoke", "pilot", "primary", "extended")
PLAN_FIELDS = ("p", "configuration", "start", "stop", "total")
CHECKPOINT = 4096
TOTALS = {"smoke": (1000,), "pilot": (100000,), "primary": (1000000,),
          "extended": (10000000, 100000000)}
P_VALUES = {"0.001", "0.0015", "0.002", "0.0025", "0.003"}
JOB_ID = re.compile(r"\d+(?:\.[a-zA-Z0-9_.-]+)?\Z")
NAME = re.compile(r"[A-Z0-9][A-Z0-9e.+-]*\Z")
TERMINAL = {"F", "X"}
SETUP = (4, 16, "04:00:00")
SMOKE = (16, 16, "04:00:00")
PILOT = (96, 256, "24:00:00")
PRODUCTION = (96, 256, "24:00:00")
REPORT = (1, 8, "24:00:00")
PBS = Path(os.environ.get("IRBP_PBS_BIN", "/opt/pbs/bin"))


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, contents):
    temporary = path.with_name(path.name + ".pending")
    with temporary.open("w") as stream:
        stream.write(contents)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_json(path, value):
    write(path, json.dumps(value, indent=2) + "\n")


def pbs(command, args, *, check=True):
    return subprocess.run([str(PBS / command), *args], check=check, capture_output=True,
                          text=True, timeout=60)


def read_plan(path, phase, *, allow_empty=False, require_full=False):
    with path.open(newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if tuple(next(reader, ())) != PLAN_FIELDS:
            raise ValueError(f"Invalid plan header: {path}")
        rows = [tuple(row) for row in reader]
    if (not rows and not allow_empty) or any(len(row) != 5 for row in rows):
        raise ValueError(f"Empty or malformed plan: {path}")
    totals = set()
    spans = {}
    for p, configuration, start, stop, total in rows:
        if p not in P_VALUES or not NAME.fullmatch(configuration):
            raise ValueError(f"Invalid point {p}/{configuration}")
        start, stop, total = map(int, (start, stop, total))
        totals.add(total)
        first = {10000000: 1000000, 100000000: 10000000}.get(total, 0)
        if (total not in TOTALS[phase] or not first <= start < stop <= total
                or (start - first) % CHECKPOINT
                or (stop != total and (stop - first) % CHECKPOINT)):
            raise ValueError(f"Invalid shot interval for {p}/{configuration}: {start}:{stop}/{total}")
        spans.setdefault((p, configuration), []).append((start, stop))
    if len(totals) > 1:
        raise ValueError("Each plan must use a single cumulative shot target")
    for point, intervals in spans.items():
        intervals.sort()
        adjacent = list(zip(intervals, intervals[1:]))
        if any(low < previous_end for (_, previous_end), (low, _) in adjacent):
            raise ValueError(f"Overlapping shot intervals for {point}")
        if require_full and (intervals[0][0] != first or intervals[-1][1] != total
                             or any(low != end for (_, end), (low, _) in adjacent)):
            raise ValueError(f"Plan does not cover the whole stage range for {point}")
    return rows


def plan_text(rows):
    target = io.StringIO()
    writer = csv.writer(target, delimiter="\t", lineterminator="\n")
    writer.writerow(PLAN_FIELDS)
    writer.writerows(rows)
    return target.getvalue()


def qstat(ids):
    jobs = {}
    ids = list(dict.fromkeys(ids))
    for offset in range(0, len(ids), 25):
        command = pbs("qstat", ["-x", "-f", "-F", "json", *ids[offset:offset+25]], check=False)
        stderr = command.stderr.strip()
        if command.returncode and (not stderr or any("Unknown Job Id" not in line
                                                   for line in stderr.splitlines())):
            raise RuntimeError(f"qstat failed: {stderr}")
        if command.stdout.strip():
            jobs.update(json.loads(command.stdout).get("Jobs", {}))
    return jobs


class Site:
    def __init__(self, stage):
        self.stage = stage
        self.state = stage / "state"
        self.submissions = self.state / "submissions"
        self.plans = self.state / "plans"
        self.halt = self.state / "HALT"
        self.source = stage / "source"
        self.job_script = self.source / "integer-relay-bp/scripts/site_job.pbs"
        self.sha = (stage / "SOURCE_SHA").read_text().strip()
        if not re.fullmatch(r"[a-f0-9]{40}", self.sha) or not self.job_script.is_file():
            raise ValueError("Expected pinned source checkout and SOURCE_SHA at stage root")
        pin = subprocess.check_output(["git", "-C", self.source, "rev-parse", "HEAD"],
                                      text=True).strip()
        dirty = subprocess.check_output(["git", "-C", self.source, "status", "--porcelain",
                                         "--untracked-files=no"], text=True)
        if self.sha != pin or dirty:
            raise ValueError("Stage checkout differs from SOURCE_SHA or has tracked edits")
        self.token = hashlib.sha256(f"{stage}\n{self.sha}".encode()).hexdigest()[:6]
        self.submissions.mkdir(parents=True, exist_ok=True)
        self.plans.mkdir(parents=True, exist_ok=True)
        (stage / "logs").mkdir(exist_ok=True)

    def groups(self, phase=None):
        candidates = []
        for p in ((phase,) if phase else PHASES):
            candidates.extend(sorted(self.submissions.glob(f"{p}-[0-9][0-9][0-9][0-9]")))
        return candidates

    def completed_rows(self, phase, *, total=None):
        completed = {}
        for group in self.groups(phase):
            rows = read_plan(group / "plan.tsv", phase, allow_empty=True)
            if not rows or (total is not None and int(rows[0][4]) != total):
                continue
            for index, row in enumerate(rows, 1):
                ok = group / "receipts" / f"run-{1 if phase == 'smoke' else index}.ok"
                if ok.is_file():
                    metrics = ok.with_suffix(".metrics.json")
                    measured = json.loads(metrics.read_text()) if metrics.is_file() else {}
                    completed[row] = {"elapsed": int(ok.read_text().split("\t")[3]), **measured}
        return completed

    def latest(self, phase):
        groups = self.groups(phase)
        return groups[-1] if groups else None

    @staticmethod
    def complete(group):
        return group is not None and (group / "receipts/report-0.ok").is_file()

    @staticmethod
    def entries(group):
        return [json.loads(path.read_text()) for path in sorted(group.glob("job-*.json"))]

    def plan_primary(self, target_hours):
        if not self.complete(self.latest("pilot")):
            raise RuntimeError("Primary sizing needs a completed pilot and its report receipt")
        rows = []
        estimates = []
        measured = self.completed_rows("pilot")
        rates_by_config = {}
        for (_, name, _, _, _), measure in measured.items():
            new_shots = measure.get("new_shots", 100000)
            if new_shots > 0:
                per_100k = max(1, measure["elapsed"]) * 100_000 / new_shots
                rates_by_config[name] = max(rates_by_config.get(name, 0), per_100k)
        for pilot_row, measure in measured.items():
            p, name, first, stop, _ = pilot_row
            if first != "0" or stop != "100000":
                raise ValueError(f"Expected full pilot range for {p}/{name}")
            new_shots = measure.get("new_shots", 100000)
            if not new_shots and name not in rates_by_config:
                raise RuntimeError(f"No timed pilot trials for {name}. Use a measured plan.")
            scale = 1_000_000 / new_shots if new_shots else None
            elapsed = measure["elapsed"]
            duration = max(1, elapsed) * scale if scale else 20 * rates_by_config[name]
            recorded_cpu = measure.get("decoder_cpu_seconds")
            worker_rss = measure.get("peak_worker_rss_kib")
            if worker_rss is not None and 96 * worker_rss * 1024 > 0.8 * (256 << 30):
                raise RuntimeError(f"Pilot RSS exceeds primary admission estimate for {p}/{name}")
            target_seconds = target_hours * 3600
            shard = int(1_000_000 * target_seconds / duration)
            shard = max(CHECKPOINT, int(shard // CHECKPOINT) * CHECKPOINT)
            estimates.append({"p": p, "configuration": name, "pilot_wall_seconds": elapsed,
                              "pilot_decoder_cpu_seconds": recorded_cpu,
                              "pilot_measured_shots": new_shots,
                              "pilot_peak_worker_rss_kib": measure.get("peak_worker_rss_kib"),
                              "estimated_cpu_hours": recorded_cpu * scale / 3600
                              if recorded_cpu is not None and scale else None,
                              "estimated_cpu_hours_upper": 96 * duration / 3600,
                              "primary_estimated_wall_seconds_one_node": duration,
                              "planned_shot_span": min(1_000_000, shard)})
            rows.extend(((p, name, start, min(1_000_000, start + shard), 1_000_000),
                         duration * min(shard, 1_000_000 - start) / 1_000_000)
                        for start in range(0, 1_000_000, shard))
        if not rows:
            raise ValueError("Pilot contained no measured points")
        # Longest ranges first to limit the tail of the two independent lanes.
        rows.sort(key=lambda item: -item[1])
        path = self.plans / "primary.tsv"
        content = plan_text(row for row, _ in rows)
        if path.exists() and path.read_text() != content:
            raise RuntimeError(f"Refusing to replace existing plan {path}")
        write(path, content)
        write_json(self.plans / "primary-estimates.json", estimates)
        family_a = set(json.loads(
            (self.source / "integer-relay-bp/configs/experiment_a.json").read_text(),
        )["configurations"])
        def resource_totals(points):
            measured_cpu = [x["estimated_cpu_hours"] for x in points]
            return {
                "points": len(points),
                "estimated_cpu_hours": sum(measured_cpu) if all(x is not None for x in measured_cpu) else None,
                "upper_cpu_hours_from_walltime": sum(x["estimated_cpu_hours_upper"] for x in points),
                "uncompressed_record_bytes": 17 * 1_000_000 * len(points),
            }
        write_json(self.plans / "primary-resources.json", {
            "experiment_A": resource_totals([x for x in estimates if x["configuration"] in family_a]),
            "experiment_B": resource_totals([x for x in estimates if x["configuration"] not in family_a
                                             or x["configuration"] == "INT4-IBM"]),
            "shared_run_union": resource_totals(estimates),
            "notes": "Family totals both count the shared control. Record sizes omit compression, metadata and logs.",
        })
        print(f"{path} ({len(rows)} PBS ranges, {len(estimates)} points)")

    def queue_one(self, group, phase, sequence, action, offset, count, resources, dependencies, total):
        receipt = group / f"job-{sequence:05d}.json"
        if receipt.is_file():
            return json.loads(receipt.read_text())["id"]
        group_num = group.name.rsplit("-", 1)[1]
        marker = {"smoke": "s", "pilot": "i", "primary": "p", "extended": "e"}[phase]
        job_name = f"i{self.token}{marker}{int(group_num):02x}{sequence:04x}"
        cpus, memory, wall = resources
        variables = {
            "IRBP_PHASE": phase, "IRBP_GROUP": group_num, "IRBP_ACTION": action,
            "IRBP_OFFSET": offset, "IRBP_COUNT": count, "IRBP_CPUS": cpus,
            "IRBP_MEM_GB": memory, "IRBP_TOKEN": self.token, "IRBP_TOTAL": total,
        }
        args = ["-q", "workq", "-N", job_name,
                "-l", f"select=1:ncpus={cpus}:mem={memory}gb,walltime={wall}",
                "-v", ",".join(f"{key}={val}" for key, val in variables.items()),
                "-o", str(self.stage / "logs") + "/"]
        if dependencies:
            args += ["-W", "depend=afterok:" + ":".join(dict.fromkeys(dependencies))]
        intent = receipt.with_suffix(".intent")
        if intent.exists():
            # A caller may have lost the qsub reply. Never blindly issue a
            # second submission for an existing intent.
            existing = pbs("qselect", ["-u", getpass.getuser(), "-N", job_name]).stdout.split()
            if len(existing) > 1:
                raise RuntimeError(f"Ambiguous prior submission for {job_name}: {existing}")
            if not existing:
                raise RuntimeError(f"No active match for uncertain submission {intent}. "
                                   "Check scheduler history and resolve the intent before retrying.")
            job_id = existing[0]
        else:
            write_json(intent, {"name": job_name, "args": args})
            command = pbs("qsub", [*args, str(self.job_script)], check=False)
            if command.returncode:
                # A transport failure may have accepted qsub. Leave the
                # intent for exact-name reconciliation on the next call.
                raise RuntimeError(f"qsub failed for {job_name}: {command.stderr.strip()}")
            job_id = command.stdout.strip()
        if not JOB_ID.fullmatch(job_id):
            raise RuntimeError(f"Invalid qsub reply for {job_name}: {job_id!r}")
        write_json(receipt, {"id": job_id, "name": job_name, "action": action, "offset": offset,
                             "count": count, "cpus": cpus, "memory_gb": memory, "walltime": wall,
                             "dependencies": dependencies, "source": self.sha,
                             "log": str(self.stage / "logs" / job_id), "submitted_utc": timestamp()})
        intent.unlink()
        print(f"{phase} {action} {offset}:{offset + count} {job_id}", flush=True)
        return job_id

    def submit(self, phase, plan, concurrency, rows_per_job, resume):
        group = self.latest(phase)
        other = [g for g in self.groups() if not g.name.startswith(phase + "-") and
                 (g / "SUBMITTED").is_file() and not self.complete(g)]
        # The pilot may queue behind the versioned smoke gate; all other
        # submissions require exclusive control over the campaign.
        prior = {"pilot": "smoke", "primary": "pilot", "extended": "primary"}.get(phase)
        predecessor = self.latest(prior) if prior else None
        after = []
        if prior and not self.complete(predecessor):
            if phase == "pilot" and predecessor and (predecessor / "SUBMITTED").is_file():
                after = [(predecessor / "SUBMITTED").read_text().strip()]
                other = [g for g in other if g != predecessor]
            else:
                raise RuntimeError(f"Required {prior} stage has not completed successfully")
        checks = [*other, group] if resume and group else other
        if any(any(candidate.glob("job-*.intent")) for candidate in checks):
            raise RuntimeError("Resolve uncertain qsub intents before another attempt")
        active_candidates = [job for candidate in checks for job in self.entries(candidate)]
        active = qstat(job["id"] for job in active_candidates)
        if any(record["job_state"] not in TERMINAL for record in active.values()):
            raise RuntimeError("Another stage or attempt is still active in this campaign")
        if self.halt.exists() and not resume:
            raise RuntimeError("Campaign stopped. Confirm and use --resume to begin another attempt")
        if group and (group / "SUBMITTED").is_file() and not resume:
            print(f"{phase} already queued: {(group / 'SUBMITTED').read_text().strip()}")
            return
        if resume and not group:
            raise RuntimeError("No prior attempt to resume")
        if group and resume and self.complete(group) and phase != "extended":
            raise RuntimeError(f"{phase} already completed successfully")

        rows = read_plan(plan, phase, require_full=True)
        total = int(rows[0][4])
        if phase == "extended":
            previous_phase, previous_total = ("primary", 1000000) if total == 10000000 else ("extended", 10000000)
            covered = self.completed_rows(previous_phase, total=previous_total)
            for point in {(row[0], row[1]) for row in rows}:
                intervals = sorted((int(r[2]), int(r[3])) for r in covered if r[:2] == point)
                first = 0 if total == 10000000 else 1000000
                for start, stop in intervals:
                    if start <= first:
                        first = max(first, stop)
                if first != previous_total:
                    raise RuntimeError(f"Extended statistics need a completed prefix at {point}")
        if resume:
            complete = self.completed_rows(phase, total=int(rows[0][4]))
            rows = [row for row in rows if row not in complete]
        metadata = {"source": self.sha, "concurrency": concurrency, "rows_per_job": rows_per_job,
                    "plan": hashlib.sha256(plan_text(rows).encode()).hexdigest(), "total": total}
        continuing_submission = group and not (group / "SUBMITTED").is_file() and not resume
        if continuing_submission:
            if json.loads((group / "attempt.json").read_text()) != metadata:
                raise RuntimeError("Reissue with the exact same plan and options as the interrupted submission")
        else:
            number = len(self.groups(phase)) + 1
            group = self.submissions / f"{phase}-{number:04d}"
            group.mkdir()
            write(group / "plan.tsv", plan_text(rows))
            write_json(group / "attempt.json", metadata)
        if resume and self.halt.exists():
            self.halt.replace(group / "previous-halt.json")
        # Separate jobs are used because the site's PBS 20.0.0 does not
        # support scheduler-enforced array concurrency limits.
        prep = self.queue_one(group, phase, 0, "prep", 0, 0, SETUP, after, total)
        tails = [prep] * concurrency
        batch_size = max(1, len(rows)) if phase == "smoke" else rows_per_job
        resources = SMOKE if phase == "smoke" else PILOT if phase == "pilot" else PRODUCTION
        sequence = 0
        for sequence, offset in enumerate(range(0, len(rows), batch_size), 1):
            lane = (sequence - 1) % concurrency
            count = min(batch_size, len(rows) - offset)
            tails[lane] = self.queue_one(group, phase, sequence, "run", offset, count,
                                        resources, [tails[lane]], total)
        final_dependencies = tails[:min(sequence, concurrency)] or [prep]
        tail = self.queue_one(group, phase, sequence + 1, "report", 0, 0, REPORT, final_dependencies, total)
        write(group / "SUBMITTED", tail + "\n")

    def monitor(self, stop_on_error):
        latest = [group for group in map(self.latest, PHASES) if group is not None]
        expected = [(group, job) for group in latest for job in self.entries(group)]
        jobs = qstat(job["id"] for _, job in expected)
        counts = Counter()
        failures = []
        owned_active = []
        for group, job in expected:
            job_id = job["id"]
            record = jobs.get(job_id)
            action = job["action"]
            start = job["offset"] + 1 if action == "run" else 0
            count = job["count"] if action == "run" and not group.name.startswith("smoke-") else 1
            def has_receipts():
                return all((group / "receipts" / f"{action}-{i}.ok").is_file()
                           for i in range(start, start + count))
            if record is None:
                counts["completed" if has_receipts() else "unknown"] += 1
                continue
            state = record["job_state"]
            counts[state] += 1
            # Exact receipt + scheduler owner + scheduler job-name checks
            # prevent deletion of another campaign even if state is wrong.
            variables = record.get("Variable_List", {})
            token = variables.get("IRBP_TOKEN") if isinstance(variables, dict) else None
            if (record.get("Job_Name") != job["name"] or
                    record.get("Job_Owner", "").split("@")[0] != getpass.getuser() or
                    (token is not None and token != self.token)):
                failures.append(f"Unexpected identity for recorded PBS job {job_id}")
                continue
            if state not in TERMINAL:
                owned_active.append((group, job, record))
            elif record.get("Exit_status", 0) not in (0, "0"):
                failures.append(f"{job_id} exited with status {record['Exit_status']}; log {job['log']}")
            elif not has_receipts():
                failures.append(f"{job_id} ended without the required output receipt; log {job['log']}")
        for group in latest:
            if (group / "FAILED").exists():
                failures.append(f"Compute job failure marker in {group}")
        if sum(record["job_state"] == "R" for _, _, record in owned_active) > 2:
            failures.append("More than two allocations active")
        cancelled = []
        cleanup_errors = []
        if (failures or self.halt.exists()) and stop_on_error:
            if not self.halt.exists():
                write_json(self.halt, {"time_utc": timestamp(), "failure": failures})
            # Cancel dependents before their predecessors to avoid releasing
            # downstream jobs. Running jobs receive PBS's normal TERM.
            for _, job, _ in reversed(owned_active):
                deletion = pbs("qdel", [job["id"]], check=False)
                if deletion.returncode:
                    cleanup_errors.append(f"{job['id']}: {deletion.stderr.strip()}")
                else:
                    cancelled.append(job["id"])
        status = {
            "checked_utc": timestamp(), "source": self.sha, "state_counts": dict(counts),
            "running": [job["id"] for _, job, record in owned_active if record["job_state"] == "R"],
            "completed_phases": [g.name for g in latest if self.complete(g)],
            "primary_complete": self.complete(self.latest("primary")),
            "primary_submitted": (self.latest("primary") is not None and
                                  (self.latest("primary") / "SUBMITTED").is_file()),
            "reported_failures": failures, "halted": self.halt.exists(), "cancelled": cancelled,
            "cleanup_errors": cleanup_errors,
        }
        write_json(self.state / "last-monitor.json", status)
        print(json.dumps(status, indent=2))
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", type=Path, default=Path.cwd())
    commands = parser.add_subparsers(dest="command", required=True)
    submit = commands.add_parser("submit")
    submit.add_argument("phase", choices=PHASES)
    submit.add_argument("--plan", type=Path)
    submit.add_argument("--concurrency", type=int, choices=(1, 2), default=2)
    submit.add_argument("--rows-per-job", type=int, default=1)
    submit.add_argument("--resume", action="store_true")
    plan = commands.add_parser("plan-primary")
    plan.add_argument("--target-hours", type=float, default=16.0)
    monitor = commands.add_parser("monitor")
    monitor.add_argument("--stop-on-error", action="store_true")
    monitor.add_argument("--advance-primary", action="store_true",
                         help="Queue primary after a successful pilot when the stage remains healthy")
    args = parser.parse_args()
    site = Site(args.stage_root.resolve())
    with (site.submissions / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "submit":
            if args.rows_per_job < 1:
                parser.error("--rows-per-job must be positive")
            default_plan = site.plans / f"{args.phase}.tsv"
            site.submit(args.phase, args.plan or default_plan, args.concurrency,
                        args.rows_per_job, args.resume)
        elif args.command == "plan-primary":
            if not math.isfinite(args.target_hours) or not 0 < args.target_hours < 24:
                parser.error("--target-hours must be between 0 and 24")
            site.plan_primary(args.target_hours)
        elif args.command == "monitor":
            status = site.monitor(args.stop_on_error)
            if (args.advance_primary and not status["halted"] and not status["reported_failures"]
                    and site.complete(site.latest("pilot")) and not status["primary_submitted"]):
                site.plan_primary(16.0)
                site.submit("primary", site.plans / "primary.tsv", 2, 1, False)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
