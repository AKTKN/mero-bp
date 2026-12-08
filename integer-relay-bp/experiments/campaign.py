"""Versioned experiment arms and immutable shot intervals."""
import json
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
CONFIGS = PACKAGE / "configs"


def read_config(name):
    return json.loads((CONFIGS / f"{name}.json").read_text())


CAMPAIGN = read_config("benchmark")
BENCHMARK = CAMPAIGN["benchmark"]
RELAY = CAMPAIGN["relay"]
EXECUTION = CAMPAIGN["execution"]
STAGES = ("smoke", "pilot", "primary", "extended")


def arms(memory_precision=None):
    spec_a = read_config("experiment_a")
    spec_b = read_config("experiment_b")
    result = {
        name: {"families": [spec_a["family"]], **options}
        for name, options in spec_a["configurations"].items()
    }
    precision = memory_precision or spec_b["precision"]
    base = {**spec_b["base"], **precision}
    bits, scale = base["magnitude_bits"], base["llr_scale"]
    if type(bits) is not int or not 1 <= bits <= 6 or not 0 < scale <= 100:
        raise ValueError("Invalid arm precision")
    if precision == spec_b["precision"]:
        prefix = "INT4"
    else:
        prefix = f"INT{bits}-S{float(scale)}"
        result[f"{prefix}-G8"] = {"families": ["B"], **base}
    for name, overrides in spec_b["controls"].items():
        result[f"{prefix}-{name}"] = {"families": [spec_b["family"]], **base, **overrides}
    return result


def limits(stage, total=None):
    spec = read_config(stage)
    if stage == "extended":
        for start, stop in spec["ranges"]:
            if total == stop:
                return start, stop
        raise ValueError("Select an extended total of 10000000 or 100000000")
    if total is not None and total != spec["stop"]:
        raise ValueError("The selected stage has a fixed shot budget")
    return spec["start"], spec["stop"]


def rates(stage):
    return read_config(stage).get("rates", BENCHMARK["rates"])


def plan(stage, p=None, names=None, total=None, memory_precision=None, family=None):
    start, stop = limits(stage, total)
    choices = arms(memory_precision)
    selected_rates = rates(stage) if p is None else [p]
    if any(rate not in rates(stage) for rate in selected_rates):
        raise ValueError(f"Physical rate {p} is outside {stage}")
    if stage == "extended" and (p is None or not names):
        raise ValueError("Select a physical rate and at least one decoder for extended statistics")
    for rate in selected_rates:
        for name in dict.fromkeys(names or choices):
            options = format_for(name, memory_precision) if name not in choices else choices[name]
            if family is None or family in options["families"]:
                yield rate, name, start, stop, stop


def decoder_options(options):
    return {
        key: options[key]
        for key in (
            "arithmetic", "magnitude_bits", "llr_scale", "memory_product",
            "memory_sampling", "beta_alphabet", "memory_scale",
        )
        if key in options
    } | {
        key: RELAY[key]
        for key in (
            "initial_leg_iterations", "subsequent_leg_iterations",
            "maximum_subsequent_legs", "zero_syndrome_shortcut",
        )
    } | {"seed": RELAY["integer_memory_seed"]}

def format_for(name, precision=None):
    choices = arms(precision)
    if name in choices:
        return choices[name]
    variant = re.match(r"^INT([1-6])-S([0-9.]+(?:e[+-]?[0-9]+)?)-", name)
    if precision is None and variant:
        bits, scale = variant.groups()
        return arms({"magnitude_bits": int(bits), "llr_scale": float(scale)})[name]
    raise ValueError(f"Unknown decoder configuration: {name}")
