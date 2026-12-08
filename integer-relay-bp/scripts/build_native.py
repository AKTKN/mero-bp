"""Build and verify a private Release extension on the current compute allocation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig


def run(args):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run(args, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--cpus", required=True, type=int)
    args = parser.parse_args()
    if args.cpus < 1:
        parser.error("--cpus must be positive")
    source = Path(__file__).resolve().parents[1]
    build = args.build.resolve()
    build.mkdir(parents=True, exist_ok=True)
    import pybind11

    compiler = os.environ.get("CXX", "c++")
    compiler_version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    extension = build / ("_integer_relay_bp" + sysconfig.get_config_var("EXT_SUFFIX"))
    cmake = shutil.which("cmake")
    if cmake:
        run([cmake, "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
             "-DBUILD_TESTING=ON", "-DINTEGER_RELAY_BP_BUILD_PYTHON=ON",
             f"-Dpybind11_DIR={pybind11.get_cmake_dir()}", f"-DPython_EXECUTABLE={sys.executable}"])
        run([cmake, "--build", build, "--parallel", str(args.cpus)])
        run(["ctest", "--test-dir", build, "--output-on-failure"])
    else:
        # The existing site image has GCC and Python headers. Keep the
        # source list and Release arithmetic flags aligned with CMake.
        common = [compiler, "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off",
                  "-Wall", "-Wextra", "-Wpedantic", "-I", str(source / "include")]
        decoder = source / "src/decoder.cpp"
        binding = source / "src/bindings.cpp"
        native_test = build / "test_core"
        pending = extension.with_suffix(".pending")
        run([*common, "-DNDEBUG", "-fPIC", "-shared", "-fvisibility=hidden",
             "-I", pybind11.get_include(), "-I", sysconfig.get_path("include"),
             decoder, binding, "-o", pending])
        pending.replace(extension)
        run([*common, decoder, source / "tests/native/test_core.cpp", "-o", native_test])
        run([native_test])
        # Verify the import from the private build directory.
        os.chdir(build)
        run([sys.executable, "-B", source / "tests/native/test_reference.py", build])
    environment = {
        "architecture": platform.machine(),
        "compiler": compiler_version,
        "extension_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
        "python": sys.version,
        "python_executable": sys.executable,
        "pybind11": pybind11.__version__,
        "pybind11_origin": pybind11.__file__,
        "cmake": cmake,
    }
    pending = build / "build.json.pending"
    pending.write_text(json.dumps(environment, indent=2) + "\n")
    pending.replace(build / "build.json")


if __name__ == "__main__":
    main()
