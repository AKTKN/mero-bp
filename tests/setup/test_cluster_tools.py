"""Tests of setup planning/configuration tools, not of a MERO decoder."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from plan_cluster import calculate
from make_cluster_configs import make_configs, replica_seed


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.profile = json.loads((ROOT / "configs/cluster_budget.example.json").read_text())

    def test_exact_native_transport_and_writer_width(self):
        result = calculate(self.profile)
        self.assertEqual(result["one_task_reserved_result_bytes"], 61952)
        self.assertEqual(result["one_task_writer_admission_bytes"], 81664)
        self.profile["num_observables"] = 1
        self.profile["estimated_writer_row_bytes"] = 117
        result = calculate(self.profile)
        self.assertEqual(result["one_task_reserved_result_bytes"], 28160)
        self.assertEqual(result["one_task_writer_admission_bytes"], 64768)

    def test_total_shots_change_disk_not_resident_workspace(self):
        first = calculate(self.profile)
        self.profile["shots_per_run"] *= 10
        second = calculate(self.profile)
        self.assertEqual(first["requested_resident_envelope_bytes"], second["requested_resident_envelope_bytes"])
        self.assertEqual(second["estimated_row_payload_bytes"], first["estimated_row_payload_bytes"] * 10)

    def test_unmeasured_example_cannot_approve_production(self):
        result = calculate(self.profile)
        self.assertEqual(result["assessment"], "FITS_DECLARED_ENVELOPE")
        self.assertEqual(result["production_status"], "MEASUREMENT_REQUIRED")

    def test_compressed_disk_measurement_does_not_reduce_writer_memory(self):
        self.profile["disk_row_size_measured"] = True
        self.profile["parquet_bytes_per_row"] = 8.125
        result = calculate(self.profile)
        self.assertEqual(result["estimated_row_payload_bytes"], 812500)
        self.assertEqual(result["native_writer_bytes_per_row"], 139)
        self.assertEqual(result["one_task_writer_admission_bytes"], 81664)
        self.profile["parquet_bytes_per_row"] = None
        with self.assertRaises(ValueError):
            calculate(self.profile)

    def test_memory_writer_and_disk_rejection(self):
        for updates in ({"allocation_bytes": 100000000},
                        {"writer_buffer_bytes": 4096, "row_group_bytes": 4096},
                        {"available_output_bytes": 1},
                        {"native_result_pool_bytes": 5120}):
            with self.subTest(updates=updates):
                data = {**self.profile, **updates}
                self.assertEqual(calculate(data)["assessment"], "REJECT")

    def test_native_byte_admission_may_reduce_count(self):
        self.profile["native_result_pool_bytes"] = 2 * 61952
        result = calculate(self.profile)
        self.assertEqual(result["assessment"], "FITS_DECLARED_ENVELOPE")
        self.assertEqual(result["inflight_tasks_fitting_result_pool"], 2)

    def test_invalid_shapes_types_and_units(self):
        for updates in ({"schema_version": True}, {"requested_cpus": True},
                        {"decoder_microbatch_shots": 257}, {"headroom_fraction": float("nan")},
                        {"task_shots": -1}, {"shots_per_run": 2**63}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                calculate({**self.profile, **updates})


class SeedTests(unittest.TestCase):
    def test_stable_distinct_indices(self):
        seeds = [replica_seed(20261203, i) for i in range(100)]
        self.assertEqual(len(set(seeds)), 100)
        self.assertEqual(seeds, [replica_seed(20261203, i) for i in range(100)])
        self.assertNotEqual(seeds[0], replica_seed(20261204, 0))

    def test_unsigned_domain(self):
        for pair in ((-1, 0), (0, 2**64), (True, 0)):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                replica_seed(*pair)


@unittest.skipUnless(importlib.util.find_spec("qec_decoder_sim") is not None,
                     "requires the pinned optional native simulator")
class NativeConfigTests(unittest.TestCase):
    def test_independent_partial_replicas_and_continuation(self):
        import yaml
        from qec_decoder_sim.benchmark import ExperimentSpec
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest_path = make_configs(ROOT / "configs/cluster_bb72.yaml", root / "configs",
                                         root / "runs", 513, 256, 20261203, 7)
            manifest = json.loads(manifest_path.read_text())
            records = manifest["replicas"]
            self.assertEqual([r["replica"] for r in records], [7, 8, 9])
            self.assertEqual([r["shots"] for r in records], [256, 256, 1])
            self.assertEqual(sum(r["shots"] for r in records), 513)
            for row in records:
                path = manifest_path.parent / row["config"]
                spec = ExperimentSpec.from_yaml(path)
                self.assertEqual(len(spec.points), 1)
                self.assertEqual(len(spec.cases), 1)
                self.assertEqual(spec.sampling.root_seed, row["root_seed"])
                self.assertEqual(spec.sampling.shots_per_point, row["shots"])
                self.assertEqual(yaml.safe_load(path.read_text())["decoders"][0]["parameters"], {})
            second = make_configs(ROOT / "configs/cluster_bb72.yaml", root / "next_configs",
                                  root / "next_runs", 1, 256, 20261203, 10)
            self.assertNotIn(json.loads(second.read_text())["replicas"][0]["root_seed"],
                             [r["root_seed"] for r in records])
            with self.assertRaises(ValueError):
                make_configs(ROOT / "configs/cluster_bb72.yaml", root / "configs",
                             root / "runs", 513, 256, 20261203, 7)

    def test_native_invalid_template_rejected_before_writes(self):
        import yaml
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            template = yaml.safe_load((ROOT / "configs/cluster_surface.yaml").read_text())
            template["execution"]["tuning"]["bogus_limit"] = 3
            source = root / "invalid.yaml"
            source.write_text(yaml.safe_dump(template))
            with self.assertRaises(ValueError):
                make_configs(source, root / "out", root / "runs", 3, 3, 1)
            self.assertFalse((root / "out").exists())
            source.write_text((ROOT / "configs/cluster_surface.yaml").read_text() + "\nschema_version: 1\n")
            with self.assertRaises(ValueError):
                make_configs(source, root / "out", root / "runs", 3, 3, 1)
            self.assertFalse((root / "out").exists())

    def test_replica_overflow_and_existing_durable_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            template = ROOT / "configs/cluster_bb72.yaml"
            with self.assertRaises(ValueError):
                make_configs(template, root / "out", root / "runs", 2, 1, 1, 2**64 - 1)
            (root / "runs/replica_00000").mkdir(parents=True)
            with self.assertRaises(ValueError):
                make_configs(template, root / "out", root / "runs", 2, 1, 1)
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
