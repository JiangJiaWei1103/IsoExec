"""Reuse only identical integer specialization, group identity, device and wire/root dtypes."""

from types import SimpleNamespace

import torch

from isoexec.ops.collectives.pik import allreduce as ar


def test_vector_admission_reuses_aligned_sizes_and_retains_tail_classes(monkeypatch):
    monkeypatch.setattr(ar, '_VEC_ADMIT', {})
    monkeypatch.setattr(ar, '_ar_vec', lambda: 4)
    monkeypatch.setattr(ar, '_capturing', lambda: False)
    monkeypatch.setattr(ar, '_group_metadata', lambda g: None)
    monkeypatch.setattr(ar, '_group_key', lambda g: g)
    calls = []

    def admit(key, partial, group, root_dtype, want):
        calls.append(key)
        ar._VEC_ADMIT[key] = want
        return want

    monkeypatch.setattr(ar, '_vec_admit', admit)
    partial = SimpleNamespace(device=torch.device('cpu'))
    def run(n, group='a', dtype=torch.float32, root=torch.float32, push=True):
        return ar._vec_resolved(4, n, dtype, root, push, partial, group, root)

    for n in (5120 * 400, 5120 * 513, 5120 * 619):
        assert run(n) == 4
    assert len(calls) == 1
    run(5120 * 400, group='b')
    run(5120 * 400, dtype=torch.bfloat16)
    run(5120 * 400, root=torch.bfloat16)
    run(5120 * 400, push=False)
    run(4 * 1025)
    run(4)  # count==1 differs even from count=1025 (same remainder).
    assert len(calls) == 7
    monkeypatch.setattr(ar, '_capturing', lambda: True)
    assert run(4 * 1026) == 1
    assert len(calls) == 7
    assert run(2**31) == 1


def test_root_cast_reuses_only_the_same_p2p_specialization(monkeypatch):
    monkeypatch.setattr(ar, 'p2p_available', lambda group: True)
    monkeypatch.setattr(ar, '_group_metadata', lambda group: SimpleNamespace(reference=group))
    monkeypatch.setattr(ar, '_p2p_shot', lambda *args: True)
    monkeypatch.setattr(ar, '_ar_vec', lambda: 4)
    monkeypatch.setattr(ar, '_FUSED_ON', False)

    def key(n, group='a', device='cuda:0'):
        partial=SimpleNamespace(is_cuda=True, numel=lambda:n, element_size=lambda:4,
                                dtype=torch.float32, device=torch.device(device))
        return ar._root_cast_key(partial, group, 4)

    first=key(5120*400)
    for n in (5120*513,5120*619,5120*32768):
        assert key(n)==first
    assert key(5120*400,group='b')!=first
    assert key(5120*400,device='cuda:1')!=first
    assert key(4*1025)!=first
    assert key(4)!=key(4*1025)
    assert key(0) is None and key(2**31) is None
    monkeypatch.setattr(ar, '_p2p_shot', lambda *args: False)
    assert key(5120*400)!=first
    monkeypatch.setattr(ar, 'p2p_available', lambda group: False)
    assert key(5120*400) is None
