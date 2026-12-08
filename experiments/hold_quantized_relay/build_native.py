"""Build one private native module using the active Python and pybind11 headers."""
from argparse import ArgumentParser
import json
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
from sysconfig import get_config_var, get_path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent


def build(directory, dependencies, family):
    if dependencies:
        sys.path.insert(0, str(dependencies))
    import pybind11

    compiler = shutil.which("c++")
    if compiler is None:
        raise RuntimeError("The active environment has no C++ compiler")
    directory.mkdir(parents=True, exist_ok=True)
    name, source = ("_hold_relay", "hold.cpp") if family == "A" else ("_quantized_relay", "quant.cpp")
    output = directory / (name + get_config_var("EXT_SUFFIX"))
    compiler_version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    command = [
        compiler, "-std=c++17", "-O3", "-fPIC", "-shared", "-fvisibility=hidden",
        "-fno-fast-math", "-ffp-contract=off", "-Wall", "-Wextra",
        "-I", pybind11.get_include(), "-I", get_path("include"),
        "-I", str(REPO / "cpp/include"),
        str(HERE / source),
        *(str(REPO / f"cpp/src/{name}.cpp") for name in ("check_update", "graph", "hard_decision")),
        "-o", str(output),
    ]
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)
    (directory / f"build-{family}.json").write_text(json.dumps({
        "command": command, "compiler": compiler_version, "python": sys.version,
        "architecture": platform.machine(), "pybind11": pybind11.__version__,
    }, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=lambda p: Path(p).resolve())
    parser.add_argument("--dependencies", type=lambda p: Path(p).resolve())
    parser.add_argument("family", choices=("A", "B"))
    args = parser.parse_args()
    build(args.build, args.dependencies, args.family)
