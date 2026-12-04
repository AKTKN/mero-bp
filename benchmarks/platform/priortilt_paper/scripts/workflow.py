"""Plan paper campaign stages and delegate PBS requests to the simulator launcher."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
REPO = PAPER.parents[2]
MANIFEST = PAPER / "experiment_manifest.json"
AUDIT = PAPER / "catalog/matrix_audit.json"
CODES = ("bb144", "bb70", "gb102")
SOURCE_IDS = ("memory_x", "memory_z")
JOB_ID = re.compile(r"[0-9]+(?:\.[A-Za-z0-9_.-]+)?")
MEMORY = re.compile(r"([1-9][0-9]*)(kb|mb|gb|tb)", flags=re.IGNORECASE)
WALLTIME = re.compile(r"[0-9]+:[0-5][0-9]:[0-5][0-9]")
TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*")


@dataclass(frozen=True)
class Point:
    code: str
    rate: str
    dataset: str
    config: Path
    artifacts: dict

    @property
    def token(self) -> str:
        return self.config.name.removesuffix(".v4.yaml")


@dataclass(frozen=True)
class Site:
    path: Path
    launcher: str
    work: Path
    runs: Path
    portable: Path | None
    cache: Path | None
    environment: dict
    prepare: dict
    simulation: dict
    override: dict


@dataclass(frozen=True)
class Task:
    point: Point | None
    work: Path
    runtime_path: Path | None
    runtime: dict | None
    commands: tuple[tuple[str, ...], ...]
    campaign: Path | None = None
    portable_locks: tuple[Path, ...] = ()


def read_json(path: Path) -> dict:
    document = json.loads(path.read_text())
    if not isinstance(document, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return document


def positive(value: str) -> int:
    if not re.fullmatch(r"[1-9][0-9]*", value) or int(value) >= 2**63:
        raise argparse.ArgumentTypeError("expected a positive signed 64-bit integer")
    return int(value)


def absolute(value: str, field: str, *, preserve_executable: bool = False) -> Path:
    path = Path(value)
    if not path.is_absolute() or "\n" in value or "\r" in value:
        raise ValueError(f"{field} must be an absolute single-line path")
    if preserve_executable:
        return path.parent.resolve() / path.name
    return path.resolve()


def load_environment(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Site profile is missing: {path}")
    # Site profiles contain shell assignments and are sourced by the upstream job as well.
    loaded = subprocess.check_output(
        ["bash", "-ec", 'set -a; source "$1" >&2; env -0', "site.env", str(path)]
    )
    return dict(os.fsdecode(item).split("=", 1) for item in loaded.split(b"\0") if item)


def allocation(env: dict, stem: str, walltime: str) -> dict:
    return {
        "cpus_per_node": positive(env.get(f"{stem}_CPUS", "2")),
        "memory": env.get(f"{stem}_MEMORY", "4gb"),
        "walltime": env.get(f"{stem}_WALLTIME", walltime),
        "queue": env.get(f"{stem}_QUEUE") or None,
    }


def scheduler_bytes(settings: dict) -> int:
    size = settings["memory"]
    match = MEMORY.fullmatch(size) if isinstance(size, str) else None
    if match is None:
        raise ValueError("PBS memory must be a positive size such as 4gb")
    magnitude, unit = match.groups()
    return int(magnitude) * 1024 ** (1 + ("kb", "mb", "gb", "tb").index(unit.lower()))


def validate_allocation(settings: dict) -> None:
    scheduler_bytes(settings)
    if type(settings["cpus_per_node"]) is not int or settings["cpus_per_node"] < 1:
        raise ValueError("PBS ncpus must be a positive integer")
    walltime = settings["walltime"]
    if (
        not isinstance(walltime, str)
        or not WALLTIME.fullmatch(walltime)
        or not any(int(part) for part in walltime.split(":"))
    ):
        raise ValueError("PBS walltime must be positive HH:MM:SS")
    queue = settings["queue"]
    if queue is not None and (not isinstance(queue, str) or not TOKEN.fullmatch(queue)):
        raise ValueError("Invalid PBS queue name")


def load_site(path: Path | None, dry_run: bool, *, load_override: bool = True) -> Site:
    explicit = path is not None
    path = (path or PAPER / "runtime/site.env").resolve()
    configured = explicit or path.exists() or not dry_run
    env = load_environment(path) if configured else {}

    def location(key: str, default: Path | None = None) -> Path | None:
        value = env.get(key)
        return absolute(value, key) if value else default

    sim = location("QEC_SIM")
    launcher = sim / "scripts/cluster/pbs_campaign.sh" if sim else None
    if configured and (launcher is None or not launcher.is_file()):
        raise ValueError(
            "QEC_SIM must name the simulator checkout containing scripts/cluster/pbs_campaign.sh"
        )
    python, conda, name = (env.get(key) for key in ("QEC_PYTHON", "QEC_CONDA", "QEC_CONDA_ENV"))
    if python and not (conda or name):
        interpreter = absolute(python, "QEC_PYTHON", preserve_executable=True)
        environment = {"kind": "python", "executable": str(interpreter)}
    elif conda and name and TOKEN.fullmatch(name) and not python:
        interpreter = absolute(conda, "QEC_CONDA", preserve_executable=True)
        environment = {"kind": "conda", "executable": str(interpreter), "name": name}
    elif configured:
        raise ValueError("Set either QEC_PYTHON or QEC_CONDA and QEC_CONDA_ENV in site.env")
    else:
        environment = {"kind": "python", "executable": "$QEC_PYTHON"}
    prep = allocation(env, "QEC_PREP", "00:30:00")
    simulation = allocation(
        {**env, "QEC_PAPER_CPUS": env.get("QEC_PAPER_NCPUS", "2")}, "QEC_PAPER", "02:00:00"
    )
    validate_allocation(prep)
    validate_allocation(simulation)
    override_file = location("QEC_PAPER_RUNTIME_OVERRIDE") if load_override else None
    override = read_json(override_file) if override_file else {}
    if override.keys() - {"default", *CODES}:
        raise ValueError("Runtime override keys must be default or benchmark code IDs")
    return Site(
        path,
        str(launcher) if launcher else "$QEC_SIM/scripts/cluster/pbs_campaign.sh",
        location("QEC_PAPER_WORK_ROOT", REPO / "work/priortilt_paper"),
        location("QEC_PAPER_RUN_ROOT", REPO / "runs/priortilt_paper"),
        location("QEC_PAPER_PORTABLE_ROOT"),
        location("QEC_BENCHMARK_CATALOG_CACHE"),
        environment,
        prep,
        simulation,
        override,
    )


def load_points(manifest: dict) -> tuple[Point, ...]:
    points = []
    for record in manifest["points"]:
        code, rate = record["code"], record["p"]
        config = PAPER / record["config"]
        expected = PAPER / "configs" / code / f"p{rate.replace('.', 'p')}.v4.yaml"
        if (
            code not in CODES
            or config != expected
            or record["dataset"] != f"priortilt_paper_{code}"
        ):
            raise ValueError(f"Invalid campaign manifest entry for {code} p={rate}")
        if not config.is_file():
            raise FileNotFoundError(f"Missing generated campaign {config}")
        points.append(Point(code, rate, record["dataset"], config, record["sources"]))
    return tuple(points)


def select(points: tuple[Point, ...], code: str | None, rate: str | None) -> tuple[Point, ...]:
    if rate is not None and code is None:
        raise ValueError("--p requires --code")
    if rate is None:
        return tuple(point for point in points if code is None or code == point.code)
    try:
        physical_rate = Decimal(rate)
    except InvalidOperation as error:
        raise ValueError(f"Invalid physical rate {rate!r}") from error
    result = tuple(
        point for point in points if point.code == code and Decimal(point.rate) == physical_rate
    )
    if len(result) != 1:
        raise ValueError(f"Rate {rate!r} is absent for {code} in the manifest")
    return result


def merge_mapping(target: dict, overrides: dict) -> dict:
    if not isinstance(overrides, dict):
        raise TypeError("Runtime override entries must be objects")
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge_mapping(target[key], value)
        else:
            target[key] = deepcopy(value)
    return target


def render_runtime(site: Site, code: str) -> dict:
    runtime = {
        "schema_version": 1,
        "execution": {"tuning": "auto"},
        "storage": {
            "path": str(site.runs / code),
            "scratch": "auto",
            "checkpoint": "5m",
            "compaction": "auto",
        },
        "logging": {"level": "summary"},
        "scheduler": {
            "kind": "pbs",
            "nodes": 1,
            **site.simulation,
            "environment": dict(site.environment),
        },
    }
    fixed = {"storage": {"path"}, "scheduler": {"kind", "nodes", "environment"}}
    for override in (site.override.get("default", {}), site.override.get(code, {})):
        if not isinstance(override, dict) or override.keys() - {
            "execution",
            "storage",
            "logging",
            "scheduler",
        }:
            raise ValueError("Runtime override must contain supported profile sections")
        for key, value in override.items():
            if not isinstance(value, dict) or fixed.get(key, set()) & value.keys():
                raise ValueError(f"Set {key} paths and scheduler environment in the site profile")
        merge_mapping(runtime, override)
    scheduler = runtime["scheduler"]
    validate_allocation(scheduler)
    execution = runtime["execution"]
    execution.setdefault("cpus", scheduler["cpus_per_node"])
    execution.setdefault("memory_limit", scheduler_bytes(scheduler))
    cpus = execution["cpus"]
    if type(cpus) is not int or not 1 <= cpus <= scheduler["cpus_per_node"]:
        raise ValueError("execution.cpus must fit the PBS allocation (including the coordinator)")
    scratch = runtime["storage"]["scratch"]
    if scratch != "auto":
        scratch = absolute(scratch, "storage.scratch")
        if (site.runs / code).is_relative_to(scratch):
            raise ValueError("Durable results must be outside staging scratch")
        runtime["storage"]["scratch"] = str(scratch)
    return runtime


def for_code(points: Iterable[Point]) -> tuple[Point, ...]:
    unique = {}
    for point in points:
        unique.setdefault(point.code, point)
    return tuple(unique.values())


def make_tasks(args, site: Site, points: tuple[Point, ...]) -> tuple[Task, ...]:
    upstream = ("sh", site.launcher)
    attempt = ("--attempt", str(args.attempt))
    if args.stage == "setup":
        work = site.work / "_environment"
        requirements = (args.requirements or PAPER / "runtime/requirements.offline.txt").resolve()
        command = (*upstream, "setup", str(site.path), str(requirements), str(work), *attempt)
        return (
            Task(None, work, None, None, (command + (("--replace",) if args.replace else ()),)),
        )
    tasks = []
    for point in for_code(points) if args.stage == "verify" else points:
        work = site.work / point.code / point.token
        verify_work = site.work / point.code / "_verify"
        if args.stage == "verify":
            work = verify_work
        runtime_path = work / f"runtime.attempt-{args.attempt}.yaml"
        if args.stage in {"submit", "verify"} and runtime_path.is_file():
            runtime = read_json(runtime_path)
            if runtime["storage"]["path"] != str(site.runs / point.code):
                raise ValueError(f"Prepared runtime uses a different dataset root: {runtime_path}")
        else:
            runtime = render_runtime(site, point.code)
        campaign = point.config
        locks = ()
        if args.input == "portable" and args.stage in {"plan", "prepare"}:
            if site.portable is None:
                raise ValueError("Set QEC_PAPER_PORTABLE_ROOT in site.env for --input portable")
            locks = tuple(
                site.portable / point.code / point.token / ident / "lock.json"
                for ident in SOURCE_IDS
            )
            campaign = work / "campaign.portable.v4.yaml"
        prepare = (
            *upstream,
            "prepare",
            str(site.path),
            str(campaign),
            str(runtime_path),
            str(work),
            *attempt,
        )
        if args.offline or locks:
            prepare += ("--offline",)
        if args.max_shots:
            prepare += ("--max-shots", str(args.max_shots))
        submit = (*upstream, "submit", str(work), *attempt)
        verify_runtime = verify_work / f"runtime.attempt-{args.attempt}.yaml"
        verify = (
            *upstream,
            "verify",
            str(site.path),
            str(verify_runtime),
            str(verify_work),
            *attempt,
        )
        commands = {
            "plan": (prepare, submit, verify),
            "prepare": (prepare,),
            "submit": (submit,),
            "verify": (verify,),
        }
        tasks.append(
            Task(point, work, runtime_path, runtime, commands[args.stage], campaign, locks)
        )
    return tuple(tasks)


def publish_once(path: Path, content: str) -> None:
    data = content.encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(data)
        temporary.flush()
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Existing staged file differs: {path}") from None


def stage_portable(task: Task) -> None:
    try:
        import yaml
    except ImportError as error:
        raise ValueError(
            "Portable YAML rendering needs PyYAML in the planner interpreter"
        ) from error

    document = yaml.safe_load(task.point.config.read_text())
    if [source["id"] for source in document["sources"]] != list(SOURCE_IDS):
        raise ValueError(f"Source roster differs from the expected X/Z pair: {task.point.config}")
    entries = []
    audit = read_json(AUDIT)
    for original, lock in zip(document["sources"], task.portable_locks, strict=True):
        source = original["id"]
        expected = task.point.artifacts[source]
        payload = lock.read_bytes()
        request = json.loads(payload)["request"]
        artifact = request["artifact"]
        if (
            request["snapshot_sha256"] != audit["snapshot_sha256"]
            or request["source"]["revision"] != audit["author_revision"]
            or request["recipe"]["id"] != expected["recipe"]
            or request["parameters"] != original["parameters"]
            or artifact["sha256"] != expected["sha256"]
            or artifact["size_bytes"] != expected["size_bytes"]
            or artifact["locator"]["upstream_path"] != expected["upstream_path"]
        ):
            raise ValueError(f"Portable bundle does not match the {source} paper artifact: {lock}")
        entries.append(
            {
                "id": source,
                "kind": "portable_bundle",
                "lock": str(lock),
                "lock_sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    document["sources"] = entries
    publish_once(task.campaign, yaml.safe_dump(document, sort_keys=False))


def stage_runtime(task: Task) -> None:
    if task.portable_locks and not (task.work / "prepared/benchmark.lock.json").is_file():
        stage_portable(task)
    if task.runtime is not None:
        publish_once(task.runtime_path, json.dumps(task.runtime, indent=2) + "\n")


def verify_prepared_roster(task: Task, attempt: int) -> None:
    jobs = task.work / "jobs" / f"attempt-{attempt}"
    if not (jobs / "ready.sha256").is_file():
        raise FileNotFoundError(f"Preparation has no readiness receipt: {jobs / 'ready.sha256'}")
    plan = read_json(jobs / "job-plan.json")
    records = plan["jobs"]
    prepared = read_json(task.work / "prepared/plan.json")["points"]
    expected_sources = {
        f"memory_{record['memory_basis'].lower()}": record["source_id"]
        for record in read_json(AUDIT)["points"]
        if record["code"] == task.point.code
        and Decimal(str(record["p"])) == Decimal(task.point.rate)
    }
    if {record["source"]: record["source_id"] for record in prepared} != expected_sources:
        raise ValueError(
            "Prepared source identities differ from the audited catalog and portable inputs"
        )
    if (
        plan["attempt"] != attempt
        or Path(plan["runtime"]) != task.runtime_path
        or len(records) != 2
        or {record["point_store_id"] for record in records}
        != {record["point_store_id"] for record in prepared}
        or len(prepared) != 2
        or any(
            len(set(record["case_ids"])) != 4 or len(record["case_ids"]) != 4 for record in records
        )
    ):
        raise ValueError(f"Prepared plan must contain two shards with four cases each: {jobs}")


def verify_catalog_snapshot(manifest: dict) -> None:
    snapshot = PAPER / manifest["catalog_snapshot"]
    if (
        hashlib.sha256(snapshot.read_bytes()).hexdigest()
        != manifest["catalog_snapshot_file_sha256"]
    ):
        raise ValueError(f"Catalog snapshot differs from the generated manifest: {snapshot}")


def claims(work: Path, stage: str, *, skip: int | None = None) -> Iterable[Path]:
    base = work / ("jobs" if stage == "submit" else stage)
    suffix = "submissions/*" if stage == "submit" else "submission"
    for path in sorted(base.glob(f"attempt-*/{suffix}")):
        attempt = path.parents[1 if stage == "submit" else 0].name
        if attempt != f"attempt-{skip}":
            yield path


def scheduler_state(job: str) -> str | None:
    for option in ("-fx", "-f"):
        try:
            result = subprocess.run(
                ["qstat", option, job], capture_output=True, text=True, timeout=10, check=False
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        states = re.findall(r"^\s*job_state\s*=\s*([A-Z])\s*$", result.stdout, re.MULTILINE)
        if result.returncode == 0 and len(states) == 1:
            return states[0]
    return None


def require_terminal(claim_paths: Iterable[Path], confirmed: set[str], checked: set[str]) -> None:
    for claim in claim_paths:
        id_file = claim / "job_id"
        output = id_file if id_file.is_file() else claim / "qsub.out"
        job = output.read_text().strip() if output.is_file() else ""
        if not JOB_ID.fullmatch(job):
            raise ValueError(
                f"Unresolved scheduler claim at {claim}; reconcile it before launching another attempt"
            )
        if job in checked:
            continue
        state = scheduler_state(job)
        if state in {"C", "F"} or (state is None and job in confirmed):
            checked.add(job)
        elif state is not None:
            raise ValueError(f"PBS job {job} is still in state {state}: {claim}")
        else:
            raise ValueError(
                f"PBS history for {job} is unavailable; inspect the site history before using --confirmed-terminal {job}"
            )


def dispatch(
    args, site: Site, tasks: tuple[Task, ...], all_points: tuple[Point, ...], manifest: dict
) -> None:
    if os.environ.get("PBS_JOBID"):
        raise ValueError("Use the PBS launcher from the login node")
    checked = set()
    confirmed = set(args.confirmed_terminal)
    roots = (
        site.work / code
        for code in CODES
        if args.stage == "setup" or any(task.point.code == code for task in tasks)
    )
    with ExitStack() as leases:
        for root in roots:
            root.mkdir(parents=True, exist_ok=True)
            guard = leases.enter_context((root / ".launch.guard").open("a+b"))
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"Another launch request is in progress under {root}") from error
        setup_attempt = args.attempt if args.stage == "setup" else None
        require_terminal(
            claims(site.work / "_environment", "setup", skip=setup_attempt), confirmed, checked
        )
        if (
            args.stage == "prepare"
            and args.input == "catalog"
            and any(not (task.work / "prepared/benchmark.lock.json").is_file() for task in tasks)
        ):
            verify_catalog_snapshot(manifest)
        for task in tasks:
            if args.stage == "submit":
                verify_prepared_roster(task, args.attempt)
                target_file = task.work / "dataset.path"
                if target_file.read_text() != f"{task.runtime['storage']['path']}\n":
                    raise ValueError(
                        f"Prepared attempt belongs to a different dataset: {target_file}"
                    )
            verify_codes = CODES if task.point is None else (task.point.code,)
            for code in verify_codes:
                paths = claims(
                    site.work / code / "_verify",
                    "verify",
                    skip=args.attempt if args.stage == "verify" else None,
                )
                require_terminal(paths, confirmed, checked)
            if args.stage in {"setup", "verify"}:
                works = (
                    site.work / point.code / point.token
                    for point in all_points
                    if point.code in verify_codes
                )
            else:
                works = (task.work,)
            for work in works:
                skip_prepare = args.attempt if args.stage in {"prepare", "submit"} else None
                skip_submit = args.attempt if args.stage == "submit" else None
                require_terminal(claims(work, "prepare", skip=skip_prepare), confirmed, checked)
                require_terminal(claims(work, "submit", skip=skip_submit), confirmed, checked)
        for task in tasks:
            if args.stage == "prepare":
                publish_once(task.work / "dataset.path", f"{task.runtime['storage']['path']}\n")
                publish_once(task.work / "campaign.path", f"{task.campaign}\n")
            if args.stage in {"prepare", "verify"}:
                stage_runtime(task)
        for task in tasks:
            subprocess.run(task.commands[0], check=True)


def describe_allocation(settings: dict) -> str:
    return (
        f"select=1:ncpus={settings['cpus_per_node']}:mem={settings['memory']} "
        f"walltime={settings['walltime']} queue={settings['queue'] or '(site default)'}"
    )


def print_plan(args, site: Site, tasks: tuple[Task, ...], default_shots: int) -> None:
    print(f"Site profile {site.path}")
    print(f"Setup/prepare/verify allocation {describe_allocation(site.prepare)}")
    print(f"Catalog cache {site.cache or '(catalog default)'}")
    printed = set()
    for task in tasks:
        if task.point is None:
            print(f"Setup work {task.work}")
        else:
            point, runtime = task.point, task.runtime
            print(f"{point.code} p={point.rate} · {point.dataset}")
            if args.stage != "verify":
                jobs = task.work / "jobs" / f"attempt-{args.attempt}" / "job-plan.json"
                cap = args.max_shots or default_shots
                if args.stage == "submit" and jobs.is_file():
                    cap = read_json(jobs)["max_shots"] or default_shots
                print(f"  X memory and Z memory, 4 decoder cases each, {cap:,} shots per basis")
                print(f"  Each simulation job {describe_allocation(runtime['scheduler'])}")
                print(f"  Prepared lock {task.work / 'prepared' / 'benchmark.lock.json'}")
                print(f"  Prepared job plan {jobs}")
            print(f"  Dataset {runtime['storage']['path']}")
            print(f"  Work {task.work}")
            for lock in task.portable_locks:
                print(f"  Portable source {lock}")
        for command in task.commands:
            if command not in printed:
                print(f"  {shlex.join(command)}")
                printed.add(command)
    if args.stage == "plan":
        count = len(tasks)
        cap = args.max_shots or default_shots
        print(f"Total {count} configurations, {2 * count} point jobs, {8 * count} decoder cases")
        print(f"Target {2 * count * cap:,} physical shots and {8 * count * cap:,} decoder rows")
        print(
            f"Verification is one full-dataset job per code ({len(for_code(task.point for task in tasks))} total)"
        )


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="campaign.sh", description=__doc__)
    parser.add_argument("stage", choices=("plan", "setup", "prepare", "submit", "verify"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--code", choices=CODES)
    selection.add_argument("--all", action="store_true", help="select every code/rate")
    parser.add_argument("--p", help="exact physical error rate; select one rate within --code")
    parser.add_argument(
        "--site", type=Path, help="trusted shared site.env (default: runtime/site.env)"
    )
    parser.add_argument("--attempt", type=positive, default=1)
    parser.add_argument(
        "--max-shots", type=positive, help="per-basis cap for prepare, kept on the submitted plan"
    )
    parser.add_argument(
        "--max-jobs", type=positive, default=2, help="maximum PBS jobs requested in this action"
    )
    parser.add_argument("--input", choices=("catalog", "portable"), default="catalog")
    parser.add_argument(
        "--offline", action="store_true", help="prepare using cached catalog data or portable locks"
    )
    parser.add_argument("--requirements", type=Path, help="requirements file for setup")
    parser.add_argument(
        "--replace", action="store_true", help="pass the upstream setup replacement option"
    )
    parser.add_argument(
        "--confirmed-terminal",
        action="append",
        default=[],
        metavar="JOB_ID",
        help="prior job confirmed terminal in site history when qstat history is unavailable",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the plan without submitting or writing files"
    )
    return parser


def main() -> None:
    parser = arguments()
    args = parser.parse_args()
    if args.stage == "setup":
        if args.code or args.p or args.all:
            parser.error("setup uses one shared environment and takes no point selector")
    elif not (args.code or args.all):
        parser.error("choose --code or --all")
    if (args.requirements or args.replace) and args.stage != "setup":
        parser.error("--requirements and --replace apply to setup")
    if args.replace and args.requirements is None:
        parser.error("--replace requires an explicit requirements file for the replacement wheel")
    if (args.max_shots or args.offline or args.input != "catalog") and args.stage not in {
        "plan",
        "prepare",
    }:
        parser.error("input mode, offline flag and shot cap are selected during prepare")
    if any(not JOB_ID.fullmatch(job) for job in args.confirmed_terminal):
        parser.error("--confirmed-terminal needs a PBS job ID")
    dry_run = args.dry_run or args.stage == "plan"
    try:
        manifest = read_json(MANIFEST)
        all_points = load_points(manifest)
        points = select(all_points, args.code, args.p)
        site = load_site(args.site, dry_run, load_override=args.stage != "submit")
        tasks = make_tasks(args, site, points)
        count = len(tasks) * (2 if args.stage == "submit" else 1)
        if args.stage != "plan" and count > args.max_jobs:
            raise ValueError(
                f"This selection requests {count} jobs; narrow it or set --max-jobs {count}"
            )
        if dry_run:
            print_plan(args, site, tasks, manifest.get("max_shots", 1_000_000))
        else:
            dispatch(args, site, tasks, all_points, manifest)
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        argparse.ArgumentTypeError,
        InvalidOperation,
    ) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
