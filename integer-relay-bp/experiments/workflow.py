"""Common CLI for preparing, running, timing and inspecting the Relay-BP study."""
from argparse import ArgumentParser
import json
from pathlib import Path

from campaign import EXECUTION, STAGES, format_for, limits, plan, rates


def selection(parser, *, p_required=False, config_required=False):
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--p", type=float, required=p_required)
    parser.add_argument("--config", required=config_required)
    parser.add_argument("--total", type=int)
    parser.add_argument("--memory-bits", type=int)
    parser.add_argument("--memory-scale-llr", type=float)


def directories(parser):
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--datasets", type=Path)


def main():
    parser = ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    listing = command.add_parser("plan", help="list versioned physical rates and shot intervals")
    selection(listing)
    listing.add_argument("--family", choices=("A", "B"))
    listing.add_argument("--max-range-shots", type=int,
                         help="Split each plan point into aligned PBS checkpoints")
    prep = command.add_parser("prepare", help="prepare or verify all offline inputs for a stage")
    selection(prep)
    directories(prep)
    prep.add_argument("--catalog-cache", type=Path)
    prep.add_argument("--materialize", action="store_true",
                      help="Publish a shared packed cohort on a compute node")
    bench = command.add_parser("run", help="run one configuration and physical rate")
    selection(bench, p_required=True, config_required=True)
    directories(bench)
    bench.add_argument("--start", type=int)
    bench.add_argument("--stop", type=int)
    bench.add_argument("--workers", type=int, default=1)
    bench.add_argument("--reuse-pilot", type=Path)
    bench.add_argument("--packed", action="store_true")
    bench.add_argument("--checkpoint-shots", type=int, default=EXECUTION["checkpoint_shots"])
    measure = command.add_parser("timing", help="measure a common single-thread decode-only cohort")
    selection(measure, p_required=True, config_required=True)
    directories(measure)
    measure.add_argument("--count", type=int, default=EXECUTION["timing_shots"])
    diagnostic = command.add_parser("probes", help="replay bounded diagnostic cohorts with the same RNG")
    directories(diagnostic)
    diagnostic.add_argument("--cohorts", type=Path)
    diagnostic.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.command == "probes":
        from probes import run_probes

        run_probes(options.root, options.datasets or options.root / "datasets",
                   options.cohorts, options.output)
        return
    precision = None
    if options.memory_bits is not None or options.memory_scale_llr is not None:
        if options.memory_bits is None or options.memory_scale_llr is None:
            parser.error("Supply both --memory-bits and --memory-scale-llr")
        precision = {"magnitude_bits": options.memory_bits, "llr_scale": options.memory_scale_llr}
    if options.command == "plan":
        names = [options.config] if options.config is not None else None
        print("p\tconfiguration\tstart\tstop\ttotal")
        span = options.max_range_shots
        checkpoint = EXECUTION["checkpoint_shots"]
        if span is not None and (span < checkpoint or span % checkpoint):
            parser.error(f"--max-range-shots must be a positive multiple of {checkpoint}")
        for rate, name, low, high, total in plan(
            options.stage, options.p, names, options.total, precision, options.family,
        ):
            step = span or high - low
            for start in range(low, high, step):
                print(rate, name, start, min(start + step, high), total, sep="\t")
        return
    datasets = options.datasets or options.root / "datasets"
    if options.command == "prepare":
        from prepare_dataset import acquire

        selected = [options.p] if options.p is not None else rates(options.stage)
        if not set(selected).issubset(rates(options.stage)):
            parser.error("Requested p is outside the stage")
        for rate in selected:
            model = acquire(datasets, rate, options.catalog_cache)
            if options.materialize:
                from packed_samples import PRIMARY_END, publish

                low, high = limits(options.stage, options.total)
                if options.stage != "extended":
                    low, high = 0, PRIMARY_END
                publish(datasets / str(rate), model, low, high)
            print(json.dumps(model, sort_keys=True), flush=True)
        return
    lo, hi = limits(options.stage, options.total)
    if options.p not in rates(options.stage):
        parser.error("Requested p is outside the stage")
    fmt = format_for(options.config, precision)
    if options.command == "timing":
        from run_benchmark import timing

        if options.count < 1:
            parser.error("--count must be positive")
        timing(options.root, datasets, options.p, options.config, fmt, hi, options.count)
        return
    from run_benchmark import run

    if min(options.workers, options.checkpoint_shots) < 1:
        parser.error("--workers and --checkpoint-shots must be positive")
    run(options.root, datasets, options.stage, options.p, options.config, fmt, lo, hi,
        lo if options.start is None else options.start,
        hi if options.stop is None else options.stop, options.workers, options.checkpoint_shots,
        options.reuse_pilot, options.packed)


if __name__ == "__main__":
    main()
