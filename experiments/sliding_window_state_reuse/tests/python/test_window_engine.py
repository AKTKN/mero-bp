import math

import numpy as np
import pytest

from mero_bp_sliding_ablation import _sliding_native as native


def topology(matrix, priors, masks):
    matrix = np.asarray(matrix, dtype=np.uint8)
    rows, columns = np.nonzero(matrix)
    assert len(rows) == len(columns)
    offsets = np.r_[0, np.cumsum(matrix.sum(axis=1))].astype(np.uint32)
    blocks = np.arange(matrix.shape[0], dtype=np.uint32)
    return native.Topology(
        offsets, columns.astype(np.uint32), blocks * 2, blocks,
        np.array([math.log((1-p)/p) for p in priors], dtype=np.float64),
        np.asarray(masks,dtype=np.uint64), 1,
    )


def simple():
    return topology(
        [[1,1,0,0,0], [0,1,1,0,0], [0,0,1,1,0], [0,0,0,1,1]],
        [0.11,0.14,0.2,0.15,0.18], [0,1,0,0,1],
    )


@pytest.mark.parametrize("steps,mode,event", [(60,"prior_tilt","pulses"), (66,"prior_tilt","pulses"),
                                             (80,"relay","relay_resets"), (140,"relay","relay_resets")])
def test_shift_precedes_pending_intervention(steps,mode,event):
    t = topology([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], [.13,.22,.09], [0,1,1])
    plan = native.WindowPlan(t,3,1)
    bits = np.array([1,0,0,0], dtype=np.uint8)
    for transfer in ("messages_global_clock", "full_state", "full_state_boundary_reset"):
        engine = native.SlidingDecoder(plan,getattr(native.Family,mode),getattr(native.Mode,transfer),steps)
        s = engine.start(7,True)
        assert engine.advance(s,bits) == (steps,1,False)
        first = dict(zip(native.SHOT_FIELDS,s.state()["metrics"],strict=True))
        saved = s.snapshot()
        r=engine.advance(s,bits)
        assert r[0] >= 1 and r[2] and engine.advance(saved,bits)==r
        assert s.state(True)==saved.state(True)
        final = dict(zip(native.SHOT_FIELDS,s.state()["metrics"],strict=True))
        assert final[event] >= first[event]+1
        assert s.state()["clock"] == steps + r[0]
        assert final["invalid_commits"]==1 and final["invalid_checks"]==1
        if mode == "prior_tilt":
            assert final["padded_history_samples"]-first["padded_history_samples"] >= 6


@pytest.mark.parametrize("family", ["standard", "prior_tilt", "relay"])
def test_dense_active_semantic_state_and_exact_edge_work(family):
    t = simple()
    plan = native.WindowPlan(t,3,1)
    dense = native.Mode.messages if family == "standard" else native.Mode.full_state
    engines = [native.SlidingDecoder(plan,getattr(native.Family,family),mode,81)
               for mode in (dense, native.Mode.full_state_active)]
    for shot, bit in enumerate(([1,1,0,1],[1,0,1,1],[0,0,0,0])):
        s = [e.start(shot, True) for e in engines]
        target = np.array(bit,dtype=np.uint8)
        for w in plan.manifest():
            result = [e.advance(k,target) for e,k in zip(engines,s,strict=True)]
            assert result[0] == result[1]
            left, right = [k.state(True) for k in s]
            for key in ("clock","next_window","correction","residual","v","c","marginal","hard","history"):
                assert left[key]==right[key]
            a, b = [dict(zip(native.SHOT_FIELDS,z["metrics"],strict=True)) for z in (left,right)]
            assert all(a[key] >= b[key] for key in ("c2v_outputs","v2c_outputs","marginal_updates"))
            assert all(a[key] == b[key] for key in set(a) - {"c2v_outputs","v2c_outputs","marginal_updates"})
            assert a["c2v_outputs"] == a["v2c_outputs"]
        assert left["metrics"][1] == int(left["metrics"][2]>0) or left["metrics"][1] == 2


def test_standard_reuse_aliases_and_partitions():
    plan = native.WindowPlan(simple(),3,1)
    det = np.array([[1,0,1,1],[0,0,0,0],[1,0,0,1],[1,0,1,1]],dtype=np.uint8)
    ids = np.array([221,0,45,8], dtype=np.uint64)
    outputs=[]
    for mode in (native.Mode.messages,native.Mode.messages_global_clock,native.Mode.full_state,
                 native.Mode.full_state_boundary_reset):
        engine = native.SlidingDecoder(plan,native.Family.standard,mode,3)
        full=engine.decode_batch(det,ids)
        chunks=[engine.decode_batch(det[i:i+1],ids[i:i+1]) for i in range(len(ids))]
        for a,c in zip(full[:2],zip(*(x[:2] for x in chunks),strict=True),strict=True):
            assert np.array_equal(a,np.concatenate(c))
        outputs.append(full)
    for cur in outputs[1:]:
        assert all(np.array_equal(a,b) for a,b in zip(cur[:2],outputs[0][:2],strict=True))


def test_observable_only_prior_mode_and_complete_commit():
    t = topology([[1,0],[1,0],[0,0]], [0.2,0.7], [1,1])
    plan=native.WindowPlan(t,3,1)
    engine=native.SlidingDecoder(plan,native.Family.standard,native.Mode.cold,1)
    decoded=engine.decode(np.zeros(3,dtype=np.uint8),5,True)
    assert decoded["correction"]==[0,1] and decoded["metrics"][0]==1
    assert decoded["metrics"][1]==0
