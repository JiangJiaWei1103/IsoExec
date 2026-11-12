"""Query immutable native process-group metadata once, while preserving fallback stubs."""

import torch.distributed as dist

from isoexec.ops.collectives.pik import allreduce as ar


def test_native_group_metadata_is_queried_once(tmp_path, monkeypatch):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    group = dist.group.WORLD
    counts = {}
    try:
        for name in ("get_world_size", "get_rank", "get_process_group_ranks"):
            original = getattr(dist, name)
            counts[name] = 0

            def counted(g=None, original=original, name=name):
                counts[name] += 1
                return original(g)

            monkeypatch.setattr(dist, name, counted)
        ar._GROUP_METADATA.clear()
        assert ar._world(group) == 1
        first = counts.copy()
        for _ in range(20):
            assert ar._world(group) == 1 and ar._rank(group) == 0 and ar._group_key(group) == (0,)
        assert counts == first
        assert all(value > 0 for value in counts.values())
    finally:
        dist.destroy_process_group()


def test_group_cache_uses_weak_references_and_checks_identity(monkeypatch):
    import gc
    import weakref
    from types import SimpleNamespace

    class Group:
        pass

    monkeypatch.setattr(ar, 'dist', SimpleNamespace(ProcessGroup=Group, get_world_size=lambda g: g.world,
                         get_rank=lambda g: 0, get_process_group_ranks=lambda g: list(range(g.world))))
    ar._GROUP_METADATA.clear()
    first, second = Group(), Group()
    first.world, second.world = 2, 4
    ar._group_metadata(first)
    # Even a recycled id must never inherit a previous group's metadata.
    ar._GROUP_METADATA[id(second)] = ar._GROUP_METADATA[id(first)]
    assert ar._world(second) == 4
    key, reference = id(first), weakref.ref(first)
    del first
    gc.collect()
    assert reference() is None and key not in ar._GROUP_METADATA
