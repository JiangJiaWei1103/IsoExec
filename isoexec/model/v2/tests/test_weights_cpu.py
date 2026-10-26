"""Checkpoint transforms precede slicing and owner aliases load only once."""

from pathlib import Path
from types import ModuleType
import sys

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from isoexec.model.v2.partition import TensorBinding
from isoexec.model.v2.source import ModelSource, ModelSourceError
from isoexec.model.v2.weights import WeightMap, WeightRef, load_checkpoint, resolve_weight_map
from isoexec.model.v2.weight_recipes import (
    SourceShapes, SourceSlice, WeightRecipe, concatenate_rows, select_rows, select_interleaved_rows,
)
from isoexec.nn.inspect import Inventory
from isoexec.runtimes.parallel import LocalSpec
from isoexec.schema import LogicalTensor, col, replicated, row
from isoexec.storage import CheckpointStore


class Stage(nn.Module):
    offset: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Parameter(torch.empty((2, 2), dtype=torch.bfloat16))
        self.alias = self.head
        self.register_buffer("offset", torch.empty(2, dtype=torch.float32))


def _center(value: torch.Tensor) -> torch.Tensor:
    return value.float() - value.float().mean(dim=0)


def _fixture():
    model = Stage()
    specs = {
        "embedding.weight": LocalSpec("embedding.weight", (4, 2), col(), 0, ((2, 4),), "bf16", 2),
        "offset": LocalSpec("offset", (2,), replicated(), None, ((0, 2),), "fp32", 2),
    }
    bindings = (
        TensorBinding("head", "embedding.weight", "parameter"),
        TensorBinding("alias", "embedding.weight", "parameter"),
        TensorBinding("offset", "offset", "buffer", synced=True),
    )
    weights = {"tokens": torch.arange(8, dtype=torch.bfloat16).reshape(4, 2),
               "bias": torch.tensor([0.3, 0.5]), "elsewhere": torch.ones(1), "vision.ignore": torch.zeros(1)}
    mapping = WeightMap({"embedding.weight": WeightRef("tokens", _center), "offset": "bias", "other": "elsewhere"},
                        ignored_prefixes=("vision.",))
    return model, specs, bindings, weights, mapping


def test_checkpoint_transforms_ties_synced_buffers_and_stage_filtering(tmp_path: Path) -> None:
    model, specs, bindings, weights, mapping = _fixture()
    checkpoint = tmp_path / "model.safetensors"
    save_file(weights, str(checkpoint))
    receipt = load_checkpoint(model, specs, bindings, mapping, checkpoint)
    assert model.head is model.alias
    assert torch.equal(model.head, _center(weights["tokens"])[2:].bfloat16())
    assert torch.equal(model.offset, weights["bias"])
    assert receipt.loaded == ("embedding.weight", "offset")
    assert receipt.transformed == ("embedding.weight",)
    assert receipt.ignored == ("vision.ignore",)
    assert receipt.stage_filtered == ("elsewhere",)


@pytest.mark.parametrize("source_dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("held_dtype,declared", [(torch.bfloat16, "bf16"), (torch.float32, "fp32")])
def test_checkpoint_cast_and_noncontiguous_local_shard(
    tmp_path: Path, source_dtype: torch.dtype, held_dtype: torch.dtype, declared: str,
) -> None:
    source = torch.linspace(-1.1, 1.1, 24, dtype=source_dtype).reshape(4, 6)
    checkpoint = tmp_path / "cast.safetensors"
    save_file({"weight": source}, str(checkpoint))
    model = nn.Module()
    model.register_parameter("weight", nn.Parameter(torch.empty((4, 3), dtype=held_dtype)))
    spec = LocalSpec("weight", (4, 6), row(), 1, ((3, 6),), declared, 2)
    expected = source[:, 3:].to(held_dtype).contiguous()
    load_checkpoint(model, {"weight": spec}, (TensorBinding("weight", "weight", "parameter"),),
                    WeightMap({"weight": "weight"}), checkpoint)
    actual = model.get_parameter("weight")
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize('recipe', [False, True])
def test_encoded_sources_refuse_from_headers_before_callbacks_or_any_destination_write(tmp_path: Path, recipe: bool) -> None:
    model, specs, bindings, weights, mapping = _fixture()
    with torch.no_grad():
        model.head.fill_(0.125)
        model.offset.fill_(0.25)
    before = model.head.detach().clone(), model.offset.detach().clone()
    # A later source must fail before an earlier ordinary destination is changed.
    weights['bias'] = weights['bias'].to(torch.float8_e4m3fn)
    callbacks = []
    def transform(value):
        callbacks.append('transform')
        return value.float()
    encoded = (select_rows('bias', offset=0, count=2) if recipe else WeightRef('bias', transform))
    mapping = WeightMap({**mapping.tensors, 'offset': encoded}, ignored_prefixes=('vision.',))
    checkpoint = tmp_path / 'encoded.safetensors'
    save_file(weights, str(checkpoint))
    with pytest.raises(ValueError, match='checkpoint encoded storage.*unsupported.*raw quantized codes'):
        load_checkpoint(model, specs, bindings, mapping, checkpoint)
    assert callbacks == []
    assert torch.equal(model.head, before[0]) and torch.equal(model.offset, before[1])


def test_shared_checkpoint_key_transforms_own_inputs_including_data_view_writes(tmp_path: Path) -> None:
    model = nn.Module()
    model.left = nn.Parameter(torch.empty(4, 2))
    model.right = nn.Parameter(torch.empty(4, 2))
    specs = {name: LocalSpec(name, (4, 2), replicated(), None, ((0, 4),), "fp32", 1)
             for name in ("left", "right")}
    bindings = tuple(TensorBinding(name, name, "parameter") for name in specs)
    def first(value):
        return value.add_(1)
    def second(value):
        value.data.view(-1).add_(2)
        return value
    mapping = WeightMap({"left": WeightRef("shared", first), "right": WeightRef("shared", second)})
    checkpoint = tmp_path / "shared.safetensors"
    save_file({"shared": torch.zeros(4, 2)}, str(checkpoint))
    receipt = load_checkpoint(model, specs, bindings, mapping, checkpoint)
    assert receipt.loaded == ("left", "right")
    assert torch.equal(model.left, torch.ones(4, 2))
    assert torch.equal(model.right, torch.full((4, 2), 2.0))
    # Re-reading the same source must not depend on transform order or mutation.
    from isoexec.storage import CheckpointStore
    store = CheckpointStore(str(checkpoint))
    try:
        assert torch.equal(store.reader("shared")[:, :], torch.zeros(4, 2))
    finally:
        store.close()


def test_local_recipes_many_to_one_and_qwen_splits_match_full_oracles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # These are source-value/read-volume checks, not native TP execution.
    weights = {key: torch.arange(rows * 8, dtype=torch.float32).reshape(rows, 8) + offset
               for key, rows, offset in (("q", 8, 0), ("k", 4, 1000), ("v", 4, 2000))}
    weights["packed"] = torch.cat([weights[key] for key in ("q", "k", "v")])
    weights["pairs"] = torch.arange(16 * 8, dtype=torch.bfloat16).reshape(16, 8)
    recipes = {"joined": concatenate_rows(("q", "k", "v")),
               "query": select_rows("packed", offset=0, count=8),
               "key": select_rows("packed", offset=8, count=4),
               "value": select_rows("packed", offset=12, count=4),
               "heads_q": select_interleaved_rows("pairs", groups=4, width=2, parts=2, part=0),
               "heads_gate": select_interleaved_rows("pairs", groups=4, width=2, parts=2, part=1)}
    # Independent legacy/global transforms; do not use recipe planning for the oracle.
    oracles = {"joined": weights["packed"],
               "query": weights["packed"].narrow(0, 0, 8).contiguous(),
               "key": weights["packed"].narrow(0, 8, 4).contiguous(),
               "value": weights["packed"].narrow(0, 12, 4).contiguous(),
               "heads_q": weights["pairs"].reshape(4, 2, 2, -1)[:, 0].reshape(8, -1).contiguous(),
               "heads_gate": weights["pairs"].reshape(4, 2, 2, -1)[:, 1].reshape(8, -1).contiguous()}
    checkpoint = tmp_path / "recipes.safetensors"
    save_file(weights, str(checkpoint))
    reads: list[int] = []
    original_reader = CheckpointStore.reader

    class ObservedReader:
        def __init__(self, reader: object) -> None:
            self.reader = reader

        def __getitem__(self, index: tuple[slice, ...]) -> torch.Tensor:
            from typing import Any, cast
            value = cast(Any, self.reader)[index]
            reads.append(value.numel())
            return value

    monkeypatch.setattr(CheckpointStore, "reader", lambda self, key: ObservedReader(original_reader(self, key)))
    baseline_identity = None
    for tp in (1, 2, 4):
        for rank in range(tp):
            model = nn.Module()
            specs = {}
            for name, full in oracles.items():
                base = LocalSpec(name, tuple(full.shape), col(), 0, ((0, full.shape[0]),), "bf16", 1)
                spec = base.with_tp(tp, rank)
                specs[name] = spec
                model.register_parameter(name, nn.Parameter(torch.empty(spec.local_shape, dtype=torch.bfloat16)))
            bindings = tuple(TensorBinding(name, name, "parameter") for name in specs)
            reads.clear()
            receipt = load_checkpoint(model, specs, bindings, WeightMap(recipes), checkpoint)
            for name, parameter in model.named_parameters():
                # Compare bits after the same declared held-dtype conversion.
                expected = specs[name].slice(oracles[name]).bfloat16()
                assert torch.equal(parameter.view(torch.uint8), expected.view(torch.uint8))
            assert sum(reads) == sum(parameter.numel() for parameter in model.parameters())
            assert receipt.transformed == tuple(recipes) and not receipt.stage_filtered
            if baseline_identity is None:
                baseline_identity = receipt.checkpoint_sha256
            assert receipt.checkpoint_sha256 == baseline_identity


def test_recipe_multi_ranges_private_inputs_and_invalid_plan_before_reads(tmp_path: Path) -> None:
    from isoexec.model.v2.weight_recipes import materialize_recipe

    weights = {"packed": torch.arange(8 * 2, dtype=torch.float32).reshape(8, 2)}
    checkpoint = tmp_path / "shared-recipe.safetensors"
    save_file(weights, str(checkpoint))
    spec = LocalSpec("selected", (8, 2), col(stride=2), 0, ((0, 2), (4, 6)), "fp32", 2, stride=2)
    selection = select_rows("packed", offset=0, count=8)

    def mutate(values: tuple[torch.Tensor, ...], _spec: LocalSpec) -> torch.Tensor:
        for value in values:
            value.data.view(-1).add_(10)
        return torch.cat(values)

    store = CheckpointStore(str(checkpoint))
    try:
        mutated = materialize_recipe(WeightRecipe(selection.sources, selection.read_plan, mutate), store, spec)
        assert torch.equal(mutated, spec.slice(weights["packed"]) + 10)
        assert torch.equal(materialize_recipe(selection, store, spec), spec.slice(weights["packed"]))
        assert torch.equal(store.reader("packed")[:, :], weights["packed"])
        reads = []

        class NoReads(CheckpointStore):
            def reader(self, key: str):
                reads.append(key)
                raise AssertionError("Invalid plan read checkpoint bytes")

        def invalid(_spec: LocalSpec, _shapes: SourceShapes) -> tuple[SourceSlice, ...]:
            return (SourceSlice("packed", (slice(0, 2), slice(None))),
                    SourceSlice("packed", (slice(7, 100), slice(None))))
        with pytest.raises(ValueError, match="bounded"):
            materialize_recipe(WeightRecipe(("packed",), invalid, mutate), NoReads(weights), spec)
        assert not reads
    finally:
        store.close()


def test_custom_recipe_projects_transpose_without_row_helper_assumptions(tmp_path: Path) -> None:
    model = nn.Module()
    model.target = nn.Parameter(torch.empty((8, 2)))
    spec = LocalSpec("target", (8, 4), row(), 1, ((2, 4),), "fp32", 2)

    def plan(local: LocalSpec, shapes: SourceShapes) -> tuple[SourceSlice, ...]:
        assert shapes["transposed"] == tuple(reversed(local.full_shape)) and local.dim == 1
        return tuple(SourceSlice("transposed", (slice(lo, hi), slice(None))) for lo, hi in local.ranges)

    recipe = WeightRecipe(("transposed",), plan, lambda values, _spec: torch.cat(values).T.contiguous())
    source = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    checkpoint = tmp_path / "transposed.safetensors"
    save_file({"transposed": source}, str(checkpoint))
    load_checkpoint(model, {"target": spec}, (TensorBinding("target", "target", "parameter"),),
                    WeightMap({"target": recipe}), checkpoint)
    assert torch.equal(model.target, spec.slice(source.T))


def test_native_ambient_device_does_not_change_v2_cpu_source_contract(tmp_path: Path) -> None:
    from isoexec.model.v2.weight_recipes import materialize_recipe

    source = torch.arange(16, dtype=torch.bfloat16).reshape(8, 2)
    checkpoint = tmp_path / "ambient-device.safetensors"
    model = nn.Module()
    names = ("recipe", "legacy", "direct", "mutated")
    specs = {name: LocalSpec(name, (4, 2), col(), 0, ((2, 4),), "bf16", 2) for name in names}
    for name in names:
        model.register_parameter(name, nn.Parameter(torch.empty((2, 2), dtype=torch.bfloat16, device="cpu")))

    def transform(value: torch.Tensor) -> torch.Tensor:
        assert value.device.type == "cpu" and value.dtype == torch.bfloat16
        # A callback factory also inherits the promised CPU context.
        return value.narrow(0, 0, 4).float() + torch.zeros(4, 2)

    def mutate(value: torch.Tensor) -> torch.Tensor:
        assert value.device.type == "cpu"
        value.data.view(-1).add_(1)
        return value.narrow(0, 0, 4)

    selection = select_rows("shared", offset=0, count=4)

    def local(values: tuple[torch.Tensor, ...], spec: LocalSpec) -> torch.Tensor:
        assert all(value.device.type == "cpu" for value in values)
        return torch.cat(values).float() + torch.zeros(spec.local_shape)

    mapping = WeightMap({"recipe": WeightRecipe(selection.sources, selection.read_plan, local),
                        "legacy": WeightRef("shared", transform),
                        "direct": "direct", "mutated": WeightRef("shared", mutate)})
    save_file({"shared": source, "direct": source[:4].clone()}, str(checkpoint))
    store = CheckpointStore(str(checkpoint))
    try:
        with torch.device("meta"):
            # Actual safetensors factory-context behavior reproduces the
            # native loader failure without using CUDA.
            assert store.reader("shared")[:2].device.type == "meta"
            standalone = materialize_recipe(selection, store, specs["recipe"])
            assert standalone.device.type == "cpu" and torch.equal(standalone, source[2:4])
            load_checkpoint(model, specs, tuple(TensorBinding(name, name, "parameter") for name in names),
                            mapping, checkpoint)
            assert torch.empty(()).device.type == "meta"  # Caller context is restored.
        for name in ("recipe", "legacy", "direct"):
            assert torch.equal(model.get_parameter(name), source[2:4])
        assert torch.equal(model.get_parameter("mutated"), source[2:4] + 1)
        assert torch.equal(store.reader("shared")[:, :], source)
        assert not torch.cuda.is_initialized()
    finally:
        store.close()


@pytest.mark.parametrize("failure", ["missing_source", "ignored_source", "encoded_source", "output_shape"])
def test_recipe_coverage_and_output_fail_before_destination_write(tmp_path: Path, failure: str) -> None:
    model = nn.Module()
    model.target = nn.Parameter(torch.full((4, 2), 99.0))
    spec = LocalSpec("target", (4, 2), replicated(), None, ((0, 4),), "fp32", 1)
    recipe = concatenate_rows(("left", "right"))
    if failure == "ignored_source":
        with pytest.raises(ValueError, match="cannot also be ignored"):
            WeightMap({"target": recipe}, ignored_keys=("right",))
        return
    weights = {"left": torch.zeros(2, 2), "right": torch.zeros(2, 2)}
    if failure == "missing_source":
        weights.pop("right")
    elif failure == "encoded_source":
        weights["left"] = torch.zeros(2, 2, dtype=torch.int32)
    else:
        recipe = WeightRecipe(recipe.sources, recipe.read_plan, lambda values, spec: values[0])
    checkpoint = tmp_path / "bad-recipe.safetensors"
    save_file(weights, str(checkpoint))
    with pytest.raises(ValueError, match="missing|encoded storage|local shape"):
        load_checkpoint(model, {"target": spec}, (TensorBinding("target", "target", "parameter"),),
                        WeightMap({"target": recipe}), checkpoint)
    assert torch.equal(model.target, torch.full((4, 2), 99.0))


def test_hf_snapshot_and_local_directory_share_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, specs, bindings, weights, mapping = _fixture()
    save_file({"tokens": weights.pop("tokens")}, str(tmp_path / "part-1.safetensors"))
    save_file(weights, str(tmp_path / "part-2.safetensors"))
    calls: list[dict[str, object]] = []

    def snapshot_download(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(tmp_path)

    hub = ModuleType("huggingface_hub")
    monkeypatch.setattr(hub, "snapshot_download", snapshot_download, raising=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    remote = load_checkpoint(model, specs, bindings, mapping, "author/checkpoint", revision="commit-sha")
    local = load_checkpoint(model, specs, bindings, mapping, tmp_path)
    assert remote == local
    assert calls == [{"repo_id": "author/checkpoint", "revision": "commit-sha",
                      "allow_patterns": ["*.safetensors", "*.safetensors.index.json"]}]


def test_weight_module_requires_complete_canonical_map(monkeypatch: pytest.MonkeyPatch) -> None:
    model, specs, _bindings, _weights, mapping = _fixture()
    inventory = Inventory(
        {"embedding.weight": LogicalTensor("embedding.weight", (4, 2), "bf16", col()),
         "other": LogicalTensor("other", (1,), "fp32", replicated())},
        buffers={"offset": LogicalTensor("offset", (2,), "fp32", specs["offset"].axis)},
        aliases=("head",),
    )
    module = ModuleType("weight_fixture.weight")
    seen: list[nn.Module] = []

    def weight_map(authored: nn.Module) -> WeightMap:
        seen.append(authored)
        return mapping

    monkeypatch.setattr(module, "weight_map", weight_map, raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    source = ModelSource("weight_fixture")
    assert resolve_weight_map(source, model, inventory) is mapping and seen == [model]
    monkeypatch.setattr(module, "weight_map", lambda _: WeightMap({"head": "tokens"}))
    with pytest.raises(ModelSourceError, match="canonical parameter owners and synchronized buffers"):
        resolve_weight_map(source, model, inventory)


@pytest.mark.parametrize("failure", ["missing", "unknown", "shape", "alias"])
def test_invalid_checkpoint_or_binding_refuses(tmp_path: Path, failure: str) -> None:
    model, specs, bindings, weights, mapping = _fixture()
    match = "Checkpoint key mismatch"
    if failure == "missing":
        del weights["bias"]
    elif failure == "unknown":
        weights["unrecognized"] = torch.zeros(1)
    elif failure == "shape":
        weights["tokens"] = torch.zeros((3, 2))
        match = "full logical shape"
    else:
        model.alias = nn.Parameter(torch.empty_like(model.head))
        match = "local tied aliases"
    checkpoint = tmp_path / "model.safetensors"
    save_file(weights, str(checkpoint))
    with pytest.raises(ValueError, match=match):
        load_checkpoint(model, specs, bindings, mapping, checkpoint)
