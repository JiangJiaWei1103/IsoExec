"""Stream logical Megatron weights into the family's declared HF packing layout."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

from ...common.vocabulary import sub_tensor_table, torch_dtype
from ...models.qwen3_5_35b_a3b.weights import (
    ONES_TO_ZERO_CENTERED,
)
from ...runtimes.parallel import _Store
from ...schema import ModelConfig, layer_ns


class HFRepacker:
    """Inverse of the loader's rename, concat and grouped-query packing declarations."""

    def __init__(self, cfg, source_shapes):
        self.table = sub_tensor_table(cfg)
        from ...models import weight_dialect_for
        dialect = weight_dialect_for(cfg)
        self.dialect = dialect.hf_dialect_map(cfg)
        self.transforms = dialect.hf_value_transforms(cfg)
        self.rows = {layer_ns(cfg, i): row for i, row in enumerate(cfg.layers)}
        recipes = {recipe.physical: recipe for recipe in self.dialect.recipes}
        self.entries = {}
        self.members = {}
        for physical, hf_name in self.dialect.renames:
            recipe = recipes.get(physical)
            members = recipe.members if recipe is not None else (physical,)
            shapes = [tuple(self.table[name].shape) for name in members]
            shape = source_shapes.get(hf_name)
            if shape is None:
                # Tiny fixtures omit untrained MTP weights. Their plain/attention layouts are
                # fully specified by the logical vocabulary and recipe.
                shape = (
                    (sum(s[0] for s in shapes), *shapes[0][1:]) if recipe else shapes[0]
                )
            self.entries[hf_name] = (recipe, members, shapes, tuple(shape))
            for name in members:
                if name in self.members:
                    raise ValueError(
                        f"hf_export.names: duplicate logical member {name}"
                    )
                self.members[name] = hf_name
        self.pending = {}
        self.seen = set()

    def add(self, name, tensor):
        if name not in self.members or name in self.seen:
            raise ValueError(
                f"hf_export.names: unknown or repeated logical tensor {name}"
            )
        self.seen.add(name)
        expected = tuple(self.table[name].shape)
        if tuple(tensor.shape) != expected:
            raise ValueError(
                f"hf_export.shape: {name} has {tuple(tensor.shape)}, expected {expected}"
            )
        expected_dtype = torch_dtype(self.table[name].dtype)
        if tensor.dtype != expected_dtype:
            raise ValueError(
                f"hf_export.dtype: {name} has {tensor.dtype}, expected {expected_dtype}"
            )
        hf_name = self.members[name]
        recipe, members, shapes, shape = self.entries[hf_name]
        cpu = tensor.detach().to(
            device="cpu", dtype=tensor.dtype, memory_format=torch.contiguous_format
        )
        transform = self.transforms.get(name)
        if transform == ONES_TO_ZERO_CENTERED:
            # Export the effective HF gamma in fp32; casting gamma to bf16 here would lose the
            # zero-centered carrier's extra resolution around one.
            cpu = cpu.to(device="cpu", dtype=torch.float32) + 1.0
        elif transform is not None:
            raise ValueError(
                f"hf_export.value_transform: unsupported {name}: {transform}"
            )
        if recipe is None:
            return hf_name, cpu.reshape(shape)
        if hf_name not in self.pending:
            self.pending[hf_name] = [
                torch.empty(shape, device="cpu", dtype=cpu.dtype),
                set(),
            ]
        packed, filled = self.pending[hf_name]
        if packed.dtype != cpu.dtype:
            raise ValueError(f"hf_export.dtype: mixed member dtypes in {hf_name}")
        index = members.index(name)
        if recipe.interleave == "concat":
            offset = sum(s[0] for s in shapes[:index])
            packed.view(-1, *shapes[0][1:]).narrow(0, offset, shapes[index][0]).copy_(
                cpu
            )
        elif recipe.interleave == "gqa_grouped":
            ns = recipe.physical.rsplit(".mixer.", 1)[0]
            heads = self.rows[ns][0].num_q_heads
            widths = [s[0] // heads for s in shapes]
            if any(s[0] % heads for s in shapes):
                raise ValueError(
                    f"hf_export.gqa_grouped: invalid head geometry for {hf_name}"
                )
            packed.view(heads, sum(widths), *shape[1:]).narrow(
                1, sum(widths[:index]), widths[index]
            ).copy_(cpu.view(heads, widths[index], *shapes[index][1:]))
        else:
            raise ValueError(f"hf_export.interleave: unsupported {recipe.interleave}")
        filled.add(name)
        if len(filled) == len(members):
            del self.pending[hf_name]
            return hf_name, packed
        return None

    def finish(self):
        missing = self.members.keys() - self.seen
        if missing or self.pending:
            raise ValueError(
                f"hf_export.names: incomplete stream; missing {sorted(missing)[:8]}"
            )


def _vote_error(tag, error):
    if dist.is_initialized():
        from ...distributed.store import (
            store_all_gather,
        )

        errors = store_all_gather(
            dist.distributed_c10d._get_default_store(),
            dist.get_rank(),
            dist.get_world_size(),
            tag,
            error,
            600,
        )
    else:
        errors = [error]
    failures = [value for value in errors if value]
    if failures:
        raise RuntimeError(f"hf_export: {failures[0]}")


def save_hf_weights(model, output_dir, source_checkpoint, *, cfg: ModelConfig, shard_bytes=1024**3):
    """Write a complete language-model export; install the HF index only after all shards.

    ``cfg`` is the CARRIER ``ModelConfig`` the host was installed with -- the one that declares this
    family's HF packing layout -- and it is a parameter rather than ``model.cfg`` because that
    attribute is the one thing the two model tiers do NOT agree about. A ``common.Stack`` holds the
    carrier there; an ``isoexec.nn`` model holds its FAMILY config, which has no layer table and no
    dialect map, so reading it here raised ``AttributeError`` on a component-tier export. The host
    that built the model holds the carrier on both tiers -- it is
    ``runtimes/megatron/host.StageSurface.cfg``, stated per tier by the two stage-surface adapters
    -- so the caller passes it and nothing here asks which tier it was handed.
    """
    from safetensors.torch import save_file

    from ... import api
    from ...schema import PlacementSpec
    from ...sync.pp_gather import pipeline_gathered_weights

    writer = not dist.is_initialized() or dist.get_rank() == 0
    output = Path(output_dir)
    temp = None
    error = ""
    try:
        if writer:
            output.mkdir(parents=True, exist_ok=True)
            if (output / "model.safetensors.index.json").exists():
                raise ValueError(
                    f"hf_export.output_dir: an HF weight index already exists in {output}"
                )
            store = _Store(os.fspath(source_checkpoint))
            try:
                keys = set(store.keys())
                from ...models import weight_dialect_for
                source_dialect = weight_dialect_for(cfg).hf_dialect_map(cfg)
                shapes = {
                    hf: store.shape(hf)
                    for _, hf in source_dialect.renames
                    if hf in keys
                }
            finally:
                store.close()
            repacker = HFRepacker(cfg, shapes)
            temp = tempfile.TemporaryDirectory(prefix=".hf-export-", dir=output)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    try:
        _vote_error(f"hf-export-{output}-prepare", error)
        shard, weight_map, total_bytes = {}, {}, 0
        buffered_bytes, shard_number = 0, 0

        def flush():
            nonlocal buffered_bytes, shard_number
            if not shard:
                return
            shard_number += 1
            filename = f"model-{shard_number:05d}.safetensors"
            save_file(shard, str(Path(temp.name) / filename), metadata={"format": "pt"})
            weight_map.update({name: filename for name in shard})
            shard.clear()
            buffered_bytes = 0

        dst = api.destination(
            PlacementSpec(
                tp=1,
                ep=1,
                dp=1,
                etp=1,
                leaves=model.placement.leaves,
                leaf_dtype=model.placement.leaf_dtype,
                side="engine",
            )
        )
        for name, tensor in pipeline_gathered_weights(model, dst=dst, synced_buffers=()):
            if not writer or error:
                continue
            try:
                item = repacker.add(name, tensor)
                if item is not None:
                    hf_name, cpu = item
                    size = cpu.numel() * cpu.element_size()
                    if buffered_bytes + size > shard_bytes:
                        flush()
                    shard[hf_name] = cpu
                    buffered_bytes += size
                    total_bytes += size
            except Exception as exc:
                # Drain the same TP/EP schedule as every peer before propagating a writer error.
                error = f"{type(exc).__name__}: {exc}"
        if writer and not error:
            try:
                repacker.finish()
                flush()
                index = {
                    "metadata": {"total_size": total_bytes},
                    "weight_map": weight_map,
                }
                index_path = Path(temp.name) / "model.safetensors.index.json"
                index_path.write_text(
                    json.dumps(index, indent=2, sort_keys=True) + "\n"
                )
                for filename in sorted(set(weight_map.values())):
                    os.replace(Path(temp.name) / filename, output / filename)
                os.replace(index_path, output / index_path.name)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        _vote_error(f"hf-export-{output}-finish", error)
    finally:
        if temp is not None:
            temp.cleanup()
