"""Generate the tiny equal-draw trace by instrumenting disposable pinned Rust copies."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


PRIOR_TILT = "f3ee0550460277750dfb431b7e329af653cf3f86094a1bf7b9e1b2aea3d73095"
RELAY = "813306a9f53abc52f19b2d6c4e2aee4ee6e397b57d90bac3104b9b3d9fb821f7"
RELAY_MIN_SUM = "9c47d4e6af9d7c03aa1ec718c756df13ef1de2311a44e3979fdb54ac612485ea"


def patch(path, expected, edits):
    original = path.read_bytes()
    if hashlib.sha256(original).hexdigest() != expected:
        raise ValueError(f"Unexpected pinned source bytes for {path}")
    revised = original.decode()
    for old, new in edits:
        if revised.count(old) != 1:
            raise ValueError(f"Instrumentation anchor is not unique in {path}: {old[:100]}")
        revised = revised.replace(old, new, 1)
    path.write_text(revised)


PRIOR_TILT_TRACE = """
                if self.bit_count == 4 && [1,2,3,54,55,56,60,61,62,63,66,67,70,775,780,781,782,785,786,787,
                    6055,6060,6061,6062].contains(&self.iterations) {
                    print!("prior_tilt {}", self.iterations);
                    for &e in &self.row_edges { print!(" {}", self.b2c[e as usize].to_bits()); }
                    for &e in &self.row_edges { print!(" {}", self.c2b[e as usize].to_bits()); }
                    for v in &self.post { print!(" {}", v.to_bits()); }
                    for v in &self.offsets { print!(" {}", v.to_bits()); }
                    for v in &self.decoding { print!(" {}", v); }
                    println!();
                }
"""

# The CoreF32 expansion is also compiled. Only CoreF64 is used by this harness.
# Converting the printed values to f64 makes the macro's types uniform.
PRIOR_TILT_TRACE = PRIOR_TILT_TRACE.replace("self.b2c[e as usize].to_bits()",
                                            "(self.b2c[e as usize] as f64).to_bits()")
PRIOR_TILT_TRACE = PRIOR_TILT_TRACE.replace("self.c2b[e as usize].to_bits()",
                                            "(self.c2b[e as usize] as f64).to_bits()")
PRIOR_TILT_TRACE = PRIOR_TILT_TRACE.replace("v.to_bits()", "(*v as f64).to_bits()")


RELAY_TRACE = """
    pub fn fixture_print_state(&self, completed: usize) {
        if self.log_prior_ratios.len() != 4 || ![1,2,3,78,79,80,81,82,83,139,140,141,142,143,199,200].contains(&completed) {
            return;
        }
        print!("relay {}", completed);
        for v in self.variable_to_check.data() { print!(" {}", v.to_f64().unwrap().to_bits()); }
        for &csc in &self.variable_to_check_nnz_map {
            print!(" {}", self.check_to_variable.data()[csc].to_f64().unwrap().to_bits());
        }
        for v in &self.posterior_ratios { print!(" {}", v.to_f64().unwrap().to_bits()); }
        for v in &self.memory_strengths { print!(" {}", v.to_f64().unwrap().to_bits()); }
        for v in &self.decoding { print!(" {}", u8::from(*v)); }
        println!();
    }

"""

RELAY_EXAMPLE = r"""
use ndarray::{array, Array2};
use relay_bp::bipartite_graph::{BipartiteGraph, SparseBipartiteGraph};
use relay_bp::bp::min_sum::MinSumDecoderConfig;
use relay_bp::bp::relay::{RelayDecoder, RelayDecoderConfig};
use relay_bp::decoder::Decoder;
use std::sync::Arc;

fn main() {
    let h = Arc::new(SparseBipartiteGraph::from_dense(array![
        [1,1,1,0], [0,1,1,1], [1,0,1,0], [0,0,0,0],
    ]));
    let min_sum = Arc::new(MinSumDecoderConfig {
        error_priors: array![0.1,0.1,0.1,0.1], gamma0: Some(0.125), ..Default::default()
    });
    let replay = Array2::from_shape_fn((3,4), |(leg, i)| {
        let u = ((leg * 41 + i * 13) % 100) as f64 / 100.0;
        -0.24 + (0.66 + 0.24) * u
    });
    let relay = Arc::new(RelayDecoderConfig {
        num_sets: 2, explicit_gammas: Some(replay), ..Default::default()
    });
    let s = array![1,0,0,1];
    let mut engine = RelayDecoder::<f64>::new(h, min_sum, relay);
    engine.fixture_prior(array![1.25,1.25,1.25,1.875]);
    let saved = engine.decode_detailed(s.view());
    print!("relay_native {}", saved.iterations);
    for v in &saved.posterior_ratios { print!(" {}", v.to_bits()); }
    for &v in &saved.decoding { print!(" {}", u8::from(v)); }
    println!(" {}", saved.success as u8);
    let h = Arc::new(SparseBipartiteGraph::from_dense(array![[1,1]]));
    let min_sum = Arc::new(MinSumDecoderConfig {
        error_priors: array![0.1,0.1], gamma0: Some(0.125), ..Default::default()
    });
    let mut engine = RelayDecoder::<f64>::new(h, min_sum, Arc::new(RelayDecoderConfig::default()));
    engine.fixture_prior(array![3.0,1.0]);
    let success = engine.decode_detailed(array![1].view());
    print!("relay_success {}", success.iterations);
    for v in &success.posterior_ratios { print!(" {}", v.to_bits()); }
    for &v in &success.decoding { print!(" {}", u8::from(v)); }
    println!(" {}", success.success as u8);
}
"""


def build_priortilt(source, scratch, environment, output):
    manifest_root = scratch / "priortilt"
    shutil.copytree(source / "decoder", manifest_root, ignore=shutil.ignore_patterns("target"))
    core = manifest_root / "src/lib.rs"
    patch(core, PRIOR_TILT, [
        ("                self.iterations += 1;",
         "                self.iterations += 1;\n" + PRIOR_TILT_TRACE),
        ("let u: f64 = self.rng.gen();",
         "let u: f64 = ((self.stat_rounds * 41 + (i as u64) * 13) % 100) as f64 / 100.0;"),
        ("            /// Posterior log-likelihood ratios after the last decode (as float64).",
         "            fn fixture_prior(&mut self, values: Vec<f64>) {\n"
         "                self.core.init_llr = values.into_iter().map(|v| v as $t).collect();\n"
         "            }\n"
         "            /// Posterior log-likelihood ratios after the last decode (as float64)."),
    ])
    subprocess.run(["cargo", "build", "--release", "--locked", "--offline", "-j", "1"],
                   cwd=manifest_root, env=environment, check=True)
    module = manifest_root / "target/release/priortilt_rs.so"
    shutil.copyfile(module.with_name("libpriortilt_rs.so"), module)
    subprocess.run([sys.executable, "-c", """
import importlib.util
import sys
import numpy as np
spec = importlib.util.spec_from_file_location('priortilt_rs', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
h = np.asarray([[1,1,1,0],[0,1,1,1],[1,0,1,0],[0,0,0,0]], dtype='uint8')
d = module.PriorTiltDecoder(h, np.full(4, 0.1), max_rounds=1002, seed=0)
d.fixture_prior([1.25,1.25,1.25,1.875])
d.set_round_schedule(np.array([120,1000], dtype=np.int64), np.array([0.196,0.118,0.1396]),
                     np.array([0.5,0.5,0.2]), np.array([0.392,0.56,1.75]),
                     np.array([1.4,1.4,2.1755]))
d.decode(np.asarray([1,0,0,1], dtype='uint8'))
assert not d.converge and d.iterations == 6072
d = module.PriorTiltDecoder(np.array([[1,1]], dtype=np.uint8), np.full(2, 0.1), seed=0)
d.fixture_prior([3.0,1.0])
hard = d.decode(np.array([1], dtype=np.uint8))
print('prior_tilt_success', d.iterations, *d.log_prob_ratios().view(np.uint64),
      *hard, int(d.converge))
""", str(module)], env=environment, stdout=output, check=True)


def build_relay(source, scratch, environment, output):
    repository = scratch / "relay"
    shutil.copytree(source, repository, ignore=shutil.ignore_patterns("target", ".git"))
    crate = repository / "crates/relay_bp"
    patch(crate / "src/bp/min_sum.rs", RELAY_MIN_SUM, [
        ("    pub fn run_iteration(&mut self, detectors: ArrayView1<Bit>) {",
         RELAY_TRACE + "    pub fn run_iteration(&mut self, detectors: ArrayView1<Bit>) {"),
    ])
    patch(crate / "src/bp/relay.rs", RELAY, [
        ("    fn init_dismem_state(relay_config: &RelayDecoderConfig) -> PosteriorUpdateState {",
         "    pub fn fixture_prior(&mut self, prior: Array1<f64>) {\n"
         "        self.bp_decoder.set_log_prior_ratio_f64(prior);\n"
         "    }\n"
         "    fn init_dismem_state(relay_config: &RelayDecoderConfig) -> PosteriorUpdateState {"),
        ("            self.bp_decoder.current_iteration += 1;",
         "            self.bp_decoder.current_iteration += 1;\n"
         "            let at = if self.num_executed_sets == 0 {self.bp_decoder.current_iteration}\n"
         "                else {80 + 60*(self.num_executed_sets-1) + self.bp_decoder.current_iteration};\n"
         "            self.bp_decoder.fixture_print_state(at);"),
    ])
    examples = crate / "examples"
    examples.mkdir(exist_ok=True)
    (examples / "fixture.rs").write_text(RELAY_EXAMPLE)
    subprocess.run(["cargo", "run", "--release", "--locked", "--offline", "--ignore-rust-version",
                    "-j", "1", "-p", "relay-bp", "--example", "fixture"],
                   cwd=repository, env=environment, stdout=output, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--priortilt-source", type=Path, required=True)
    parser.add_argument("--relay-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    environment = {**os.environ, "PYO3_PYTHON": sys.executable,
                   "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                   "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with TemporaryDirectory(prefix="sliding-kernel-source-") as directory:
        scratch = Path(directory)
        trace = scratch / "trace.txt"
        with trace.open("wb") as output:
            build_priortilt(args.priortilt_source, scratch, environment, output)
            build_relay(args.relay_source, scratch, environment, output)
        args.output.write_bytes(trace.read_bytes())


if __name__ == "__main__":
    main()
