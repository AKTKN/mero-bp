"""Independent endpoint/storage and worker/rebatch checks on a fixed tiny DEM."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import multiprocessing as mp
import os
from types import SimpleNamespace

import numpy as np
import pytest
from qec_decoder_sim.benchmark.models import SamplingIdentity
from qec_decoder_sim.benchmark.sampling import DemSampler, unpack_detectors
import stim

from mero_bp_sliding_ablation import _sliding_native as native, runner


class TinyProfile:
    @staticmethod
    def project_packed(data):
        return unpack_detectors(data, 4)


def test_common_physical_ids_parallel_resume_and_endpoint_counts(tmp_path):
    dem = "\n".join((
        "error(0.03) D0 D1 L0", "error(0.05) D1 D2", "error(0.11) D2 D3 L0",
        "error(0.09) L0",
    ))
    identity = SamplingIdentity(sha256(dem.encode()).hexdigest(), 2026120611, stim.__version__)
    sampler = DemSampler(dem, identity, runner.BLOCK * 8)
    top = native.Topology(
        np.uint32([0,1,3,5,6]), np.uint32([0,0,1,1,2,2]),
        np.uint32([0,1,2,3]), np.uint32([0,1,2,3]),
        np.array([3.47,2.94,2.09,2.31]), np.uint64([1,0,1,1]), 1,
    )
    plan = native.WindowPlan(top, 3, 1)
    setting = runner.Setting(3,1,4)
    arms = tuple(
        (a, native.SlidingDecoder(plan, getattr(native.Family,a.decoder_family),
                                  getattr(native.Mode,a.transfer_mode),4),
         4,plan.manifest())
        for a in runner.primary(setting)
    )
    manifest = {
        "target_shots": runner.BLOCK * 8, "sample_set_id": sampler.sample_set_id,
        "arms": [runner.asdict(a) for a,*_ in arms],
    }

    def execute(workers, microbatch, indices):
        study = runner.WorkerStudy(TinyProfile(), sampler, arms, sampler.sample_set_id, microbatch)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                                 initializer=runner.set_worker, initargs=(study,)) as executor:
            return list(executor.map(runner.calculate_block, indices))

    sequential = execute(1, 17, range(8))
    shards = tmp_path / "shards"
    shards.mkdir()
    for i in (0, 1, 3):
        runner.checkpoint(shards, manifest, sequential[i])
    resume = runner.committed_shards(shards, manifest)
    assert set(resume) == {0, 1, 3}
    pending = (7, 6, 5, 4, 2)
    workers = min(8, len(os.sched_getaffinity(0)))
    for result, i in zip(execute(workers, 64, pending), pending, strict=True):
        # Ignore resource clocks and PIDs. All semantic columns are exact.
        for table, expected in zip(result[:2], sequential[i][:2], strict=True):
            for a,b in zip(table, expected, strict=True):
                assert a[0] == b[0]
                assert all(np.array_equal(a[1][x],b[1][x]) for x in a[1])
        runner.checkpoint(shards, manifest, result)
    assert sorted(runner.committed_shards(shards, manifest)) == list(range(8))
    shard = shards / "000000000" / runner.ENDPOINT
    with shard.open("ab") as stream:
        stream.write(b"must reject")
    with pytest.raises(ValueError, match="content changed"):
        runner.committed_shards(shards, manifest)


def test_endpoint_union_and_observable_only_error():
    metrics = np.zeros((4,len(native.SHOT_FIELDS)),dtype=np.uint64)
    metrics[:,native.SHOT_FIELDS.index("invalid_commits")]=[0,1,0,1]
    out=runner.endpoint_stats(metrics,np.arange(4,dtype=np.uint64),np.uint64([0,0,1,1]))
    assert out["E"].tolist()==[False,False,True,True]
    assert out["U"].tolist()==[False,True,False,True]
    assert out["W"].tolist()==[False,False,True,False]
    assert out["F"].tolist()==[False,True,True,True]


def test_native_workspace_stays_bounded_with_shots_and_stream_length():
    capacities = []
    for rows in (7,13):
        top = native.Topology(
            np.arange(rows+1,dtype=np.uint32), np.arange(rows,dtype=np.uint32),
            np.arange(rows,dtype=np.uint32), np.arange(rows,dtype=np.uint32),
            np.full(rows,4.0), np.zeros(rows,dtype=np.uint64),1,
        )
        plan = native.WindowPlan(top,3,1)
        decoder = native.SlidingDecoder(plan,native.Family.prior_tilt,native.Mode.full_state,2)
        bytes_small = decoder.decode_batch(np.zeros((8,rows),dtype=np.uint8),np.arange(8,dtype=np.uint64))[2]
        bytes_big = decoder.decode_batch(np.zeros((16,rows),dtype=np.uint8),np.arange(16,dtype=np.uint64))[2]
        assert bytes_small == bytes_big
        capacities.append(bytes_big)
    assert capacities[0] == capacities[1]
