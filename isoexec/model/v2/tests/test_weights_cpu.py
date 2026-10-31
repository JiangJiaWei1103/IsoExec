"""HF name/conversion semantics and the production CPU-to-local-shard loader."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import PretrainedConfig
from transformers.core_model_loading import (
    Chunk,
    Concatenate,
    ConversionOps,
    MergeModulelist,
    Split,
    Transpose,
    WeightConverter,
    WeightRenaming,
)

from isoexec.model.v2.partition import TensorBinding
from isoexec.model.v2.source import ModelSource, ModelSourceError
from isoexec.model.v2.weights import CheckpointMapping, load_checkpoint, resolve_checkpoint_conversion_mapping
from isoexec.nn.inspect import Inventory
from isoexec.runtimes.parallel import LocalSpec
from isoexec.schema import LogicalTensor, TieDecl, col, replicated, row
from isoexec.storage import CheckpointStore
from isoexec.weights import AddScalar, Deinterleave


def test_local_checkpoint_resolution_does_not_import_transformers(tmp_path):
    checkpoint = tmp_path / "model.safetensors"
    save_file({"weight": torch.zeros(1)}, str(checkpoint))
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from isoexec.model.v2.weights import resolve_checkpoint\n"
            "assert str(resolve_checkpoint(sys.argv[1])) == sys.argv[1]\n"
            "assert 'transformers' not in sys.modules\n",
            str(checkpoint),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


class Center(ConversionOps):
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        value = input_dict[source_patterns[0]][0].float()
        return {target_patterns[0]: value - value.mean(dim=0)}


class Stage(nn.Module):
    offset: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Parameter(torch.empty((2, 2), dtype=torch.bfloat16))
        self.alias = self.head
        self.register_buffer("offset", torch.empty(2, dtype=torch.float32))


def _fixture():
    model = Stage()
    specs = {
        "embedding.weight": LocalSpec("embedding.weight", (4, 2), col(), 0, ((2, 4),), "bf16", 2),
        "offset": LocalSpec("offset", (2,), replicated(), None, ((0, 2),), "fp32", 2),
    }
    inventory = Inventory(
        {
            "embedding.weight": LogicalTensor("embedding.weight", (4, 2), "bf16", col()),
            "other": LogicalTensor("other", (1,), "fp32", replicated()),
        },
        buffers={"offset": LogicalTensor("offset", (2,), "fp32", replicated())},
        ties=(TieDecl("embedding.weight", ("head", "alias")),),
    )
    bindings = (
        TensorBinding("head", "embedding.weight", "parameter"),
        TensorBinding("alias", "embedding.weight", "parameter"),
        TensorBinding("offset", "offset", "buffer", synced=True),
    )
    weights = {
        "tokens": torch.arange(8, dtype=torch.bfloat16).reshape(4, 2),
        "bias": torch.tensor([0.3, 0.5]),
        "elsewhere": torch.ones(1),
        "vision.ignore": torch.zeros(1),
    }
    mapping = CheckpointMapping(
        (
            WeightConverter("^tokens$", "embedding.weight", [Center()]),
            WeightRenaming("^bias$", "offset"),
            WeightRenaming("^elsewhere$", "other"),
        ),
        inventory,
        ignored_patterns=(r"^vision\.",),
    )
    return model, specs, bindings, weights, mapping


def _single(shape: tuple[int, ...], spec: LocalSpec, *transforms: WeightRenaming | WeightConverter):
    model = nn.Module()
    model.register_parameter(
        "target",
        nn.Parameter(torch.empty(spec.local_shape, dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[spec.dtype])),
    )
    mapping = CheckpointMapping(
        tuple(transforms), Inventory({"target": LogicalTensor("target", shape, spec.dtype, spec.axis)})
    )
    return model, {"target": spec}, (TensorBinding("target", "target", "parameter"),), mapping


@pytest.mark.parametrize("operation", [Split(dim=0), Chunk(dim=0), Transpose()])
def test_renamed_converter_source_collision_refuses_before_writes(tmp_path, operation):
    shape = (4, 2)
    model, specs, bindings, mapping = _single(
        shape, LocalSpec("target", shape, replicated(), None, ((0, 4),), "fp32", 1),
        WeightRenaming(r"^prefix\.", ""), WeightConverter(r"^packed$", "target", [operation]),
    )
    source_shape = (2, 4) if isinstance(operation, Transpose) else shape
    source = torch.arange(8, dtype=torch.float32).reshape(source_shape)
    checkpoint = tmp_path / "duplicated.safetensors"
    save_file({"packed": source, "prefix.packed": source + 100}, str(checkpoint))
    with torch.no_grad():
        model.get_parameter("target").fill_(-5)
    with pytest.raises(ValueError, match="Multiple checkpoint.*packed"):
        load_checkpoint(model, specs, bindings, mapping, checkpoint)
    assert torch.equal(model.get_parameter("target"), torch.full(shape, -5.0))


@pytest.mark.parametrize("operation", [Concatenate(dim=0), MergeModulelist(dim=0)])
def test_distinct_renamed_sources_can_share_one_hf_aggregation_pattern(tmp_path, operation):
    first, second = torch.arange(4, dtype=torch.float32).reshape(2, 2), torch.full((2, 2), 20.0)
    expected = torch.cat((first, second)) if isinstance(operation, Concatenate) else torch.stack((first, second))
    shape = tuple(expected.shape)
    model, specs, bindings, mapping = _single(
        shape, LocalSpec("target", shape, replicated(), None, ((0, shape[0]),), "fp32", 1),
        WeightRenaming(r"^prefix\.", ""),
        WeightConverter(r"^experts\.\d+\.weight$", "target", [operation]),
    )
    save_file({"prefix.experts.10.weight": second, "prefix.experts.2.weight": first}, str(tmp_path / "list.safetensors"))
    load_checkpoint(model, specs, bindings, mapping, tmp_path)
    assert torch.equal(model.get_parameter("target"), expected)


def test_custom_hf_operation_can_consume_distinct_sources_matching_one_pattern(tmp_path):
    class SumInputs(ConversionOps):
        def convert(self, input_dict, source_patterns, target_patterns, **kwargs) -> dict[str, Any]:
            return {target_patterns[0]: torch.stack(input_dict[source_patterns[0]]).sum(dim=0)}

    shape = (2, 2)
    first, second = torch.arange(4, dtype=torch.float32).reshape(shape), torch.full(shape, 20.0)
    model, specs, bindings, mapping = _single(
        shape, LocalSpec("target", shape, replicated(), None, ((0, 2),), "fp32", 1),
        WeightConverter(r"^parts\.\d+$", "target", [SumInputs()]),
    )
    save_file({"parts.0": first, "parts.1": second}, str(tmp_path / "custom.safetensors"))
    load_checkpoint(model, specs, bindings, mapping, tmp_path)
    assert torch.equal(model.get_parameter("target"), first + second)


@pytest.mark.parametrize("pattern,ignored", [(r"^visual\.", True), (r"^vision\.", False)])
def test_hf_unexpected_key_patterns_match_renamed_names(tmp_path, pattern, ignored):
    model, specs, bindings, weights, mapping = _fixture()
    mapping = replace(mapping, transforms=(WeightRenaming(r"^vision\.", "visual."), *mapping.transforms),
                      ignored_patterns=(pattern,))
    save_file(weights, str(tmp_path / "ignored.safetensors"))
    if ignored:
        receipt = load_checkpoint(model, specs, bindings, mapping, tmp_path)
        assert receipt.ignored == ("vision.ignore",)
    else:
        with pytest.raises(ValueError, match=r"unknown=.*visual\.ignore"):
            load_checkpoint(model, specs, bindings, mapping, tmp_path)


@pytest.mark.parametrize("pattern,ignored", [(r"^visual\.", True), (r"^visual\.left$", False)])
def test_all_expanded_unexpected_targets_must_match_hf_ignore_rules(tmp_path, pattern, ignored):
    model, specs, bindings, weights, mapping = _fixture()
    converter = WeightConverter(r"^vision\.ignore$", ["visual.left", "visual.right"], [Split(dim=0)])
    mapping = replace(mapping, transforms=(*mapping.transforms, converter), ignored_patterns=(pattern,))
    save_file(weights, str(tmp_path / "ignored.safetensors"))
    if ignored:
        receipt = load_checkpoint(model, specs, bindings, mapping, tmp_path)
        assert receipt.ignored == ("vision.ignore",)
    else:
        with pytest.raises(ValueError, match=r"unknown=.*visual\.right"):
            load_checkpoint(model, specs, bindings, mapping, tmp_path)


def test_checkpoint_transforms_ties_synced_buffers_and_stage_filtering(tmp_path: Path) -> None:
    model, specs, bindings, weights, mapping = _fixture()
    checkpoint = tmp_path / "model.safetensors"
    save_file(weights, str(checkpoint))
    receipt = load_checkpoint(model, specs, bindings, mapping, checkpoint)
    assert model.head is model.alias
    full = weights["tokens"].float()
    assert torch.equal(model.head, (full - full.mean(dim=0))[2:].bfloat16())
    assert torch.equal(model.offset, weights["bias"])
    assert set(receipt.loaded) == {"embedding.weight", "offset"}
    assert receipt.transformed == ("embedding.weight",)
    assert receipt.ignored == ("vision.ignore",)
    assert receipt.stage_filtered == ("elsewhere",)


@pytest.mark.parametrize("source_dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("held_dtype,declared", [(torch.bfloat16, "bf16"), (torch.float32, "fp32")])
def test_checkpoint_cast_and_noncontiguous_local_shard(tmp_path, source_dtype, held_dtype, declared):
    source = torch.linspace(-1.1, 1.1, 24, dtype=source_dtype).reshape(4, 6)
    checkpoint = tmp_path / "cast.safetensors"
    save_file({"target": source}, str(checkpoint))
    model, specs, bindings, mapping = _single((4, 6), LocalSpec("target", (4, 6), row(), 1, ((3, 6),), declared, 2))
    parameter = model.get_parameter("target")
    load_checkpoint(model, specs, bindings, mapping, checkpoint)
    assert model.get_parameter("target") is parameter
    expected = source[:, 3:].to(held_dtype).contiguous()
    assert torch.equal(parameter.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("key", ["bias", "tokens", "elsewhere"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.float8_e4m3fn])
def test_encoded_sources_refuse_from_headers_before_callbacks_or_any_write(tmp_path, key, dtype):
    model, specs, bindings, weights, mapping = _fixture()
    with torch.no_grad():
        model.head.fill_(0.125)
        model.offset.fill_(0.25)
    before = model.head.detach().clone(), model.offset.detach().clone()
    weights[key] = weights[key].to(dtype)
    save_file(weights, str(tmp_path / "bad.safetensors"))
    with pytest.raises(ValueError, match="checkpoint encoded storage.*unsupported.*raw quantized codes"):
        load_checkpoint(model, specs, bindings, mapping, tmp_path)
    assert torch.equal(model.head, before[0]) and torch.equal(model.offset, before[1])


def test_header_shape_error_refuses_before_any_destination_write(tmp_path):
    model, specs, bindings, weights, mapping = _fixture()
    with torch.no_grad():
        model.head.fill_(99)
        model.offset.fill_(88)
    weights["bias"] = torch.zeros(3)
    save_file(weights, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="full logical shape"):
        load_checkpoint(model, specs, bindings, mapping, tmp_path)
    assert torch.equal(model.head, torch.full_like(model.head, 99))
    assert torch.equal(model.offset, torch.full_like(model.offset, 88))


def test_later_invalid_output_refuses_before_first_output_of_same_group_is_copied(tmp_path):
    class InvalidSplit(ConversionOps):
        def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
            return {target_patterns[0]: input_dict[source_patterns[0]][0], target_patterns[1]: torch.zeros(3)}

    model, specs, bindings, weights, mapping = _fixture()
    with torch.no_grad():
        model.head.fill_(99)
        model.offset.fill_(88)
    del weights["bias"]
    mapping = CheckpointMapping(
        (WeightConverter("tokens", ["embedding.weight", "offset"], [InvalidSplit()]), mapping.transforms[-1]),
        mapping.inventory,
        ignored_patterns=mapping.ignored_patterns,
    )
    save_file(weights, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="offset: converted shape.*full logical shape"):
        load_checkpoint(model, specs, bindings, mapping, tmp_path)
    assert torch.equal(model.head, torch.full_like(model.head, 99))
    assert torch.equal(model.offset, torch.full_like(model.offset, 88))


def test_converter_owns_inputs_and_repeated_load_has_no_collected_state(tmp_path):
    class Mutate(ConversionOps):
        def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
            value = input_dict[source_patterns[0]][0]
            value.data.view(-1).add_(2)
            return {target_patterns[0]: value}

    source = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    checkpoint = tmp_path / "shared.safetensors"
    save_file({"shared": source}, str(checkpoint))
    converter = WeightConverter("shared", "target", [Mutate()])
    model, specs, bindings, mapping = _single(
        (4, 2), LocalSpec("target", (4, 2), col(), 0, ((2, 4),), "fp32", 2), converter
    )
    for _ in range(2):
        load_checkpoint(model, specs, bindings, mapping, checkpoint)
        assert torch.equal(model.get_parameter("target"), source[2:] + 2)
        assert not converter.collected_tensors and not converter.layer_targets and not converter.was_used()
    store = CheckpointStore(str(checkpoint))
    try:
        assert torch.equal(store.reader("shared")[:, :], source)
    finally:
        store.close()


def test_hf_concatenate_order_split_groups_and_tp_slices_match_full_oracles(tmp_path):
    weights = {
        name: torch.arange(size * 8, dtype=torch.float32).reshape(size, 8) + offset
        for name, size, offset in (("src.q", 8, 0), ("src.k", 4, 1000), ("src.v", 4, 2000))
    }
    weights["packed"] = torch.cat([weights[name] for name in ("src.q", "src.k", "src.v")])
    weights["pairs"] = torch.arange(16 * 8, dtype=torch.bfloat16).reshape(16, 8)
    transforms = (
        WeightConverter([r"src\.q", r"src\.k", r"src\.v"], "joined", [Concatenate(dim=0)]),
        WeightConverter("^packed$", ["query", "key", "value"], [Split(dim=0)]),
        WeightConverter("^pairs$", ["heads_q", "heads_gate"], [Deinterleave(groups=4, parts=2), Split(dim=0)]),
    )
    oracles = {
        "joined": weights["packed"],
        "query": weights["packed"][:8],
        "key": weights["packed"][8:12],
        "value": weights["packed"][12:],
        "heads_q": weights["pairs"].reshape(4, 2, 2, 8)[:, 0].reshape(8, 8),
        "heads_gate": weights["pairs"].reshape(4, 2, 2, 8)[:, 1].reshape(8, 8),
    }
    # Separate files prove that one many-to-one group can span checkpoint shards.
    save_file({"src.k": weights.pop("src.k")}, str(tmp_path / "part-1.safetensors"))
    save_file(weights, str(tmp_path / "part-2.safetensors"))
    inventory = Inventory(
        {name: LogicalTensor(name, tuple(full.shape), "bf16", col()) for name, full in oracles.items()}
    )
    baseline_identity = None
    for tp in (1, 2, 4):
        for rank in range(tp):
            model, specs = nn.Module(), {}
            for name, full in oracles.items():
                specs[name] = LocalSpec(name, tuple(full.shape), col(), 0, ((0, full.shape[0]),), "bf16", 1).with_tp(
                    tp, rank
                )
                model.register_parameter(name, nn.Parameter(torch.empty(specs[name].local_shape, dtype=torch.bfloat16)))
            bindings = tuple(TensorBinding(name, name, "parameter") for name in specs)
            receipt = load_checkpoint(model, specs, bindings, CheckpointMapping(transforms, inventory), tmp_path)
            for name, parameter in model.named_parameters():
                expected = specs[name].slice(oracles[name]).bfloat16().contiguous()
                assert torch.equal(parameter.view(torch.uint8), expected.view(torch.uint8))
            assert set(receipt.transformed) == set(oracles) and not receipt.stage_filtered
            if baseline_identity is None:
                baseline_identity = receipt.checkpoint_sha256
            assert receipt.checkpoint_sha256 == baseline_identity


def test_transpose_and_multiple_local_ranges(tmp_path):
    source = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    checkpoint = tmp_path / "transpose.safetensors"
    save_file({"source": source}, str(checkpoint))
    spec = LocalSpec("target", (8, 4), row(), 1, ((0, 1), (2, 3)), "fp32", 2)
    model, specs, bindings, mapping = _single((8, 4), spec, WeightConverter("source", "target", [Transpose(0, 1)]))
    load_checkpoint(model, specs, bindings, mapping, checkpoint)
    assert torch.equal(model.get_parameter("target"), torch.cat((source.T[:, :1], source.T[:, 2:3]), dim=1))


def test_rename_only_reads_local_slice_and_filtered_group_reads_no_values(tmp_path, monkeypatch):
    source = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    save_file({"target": source, "other": torch.zeros(4, 4)}, str(tmp_path / "model.safetensors"))
    spec = LocalSpec("target", (8, 4), col(), 0, ((4, 8),), "fp32", 2)
    model, specs, bindings, mapping = _single((8, 4), spec)
    logical = {**mapping.inventory.tensors, "other": LogicalTensor("other", (4, 4), "fp32", replicated())}
    mapping = CheckpointMapping((WeightConverter("^other$", "other", [AddScalar(1)]),), Inventory(logical))
    reads = []
    original = CheckpointStore.reader

    class Observed:
        def __init__(self, key, reader):
            self.key, self.reader = key, reader

        def __getitem__(self, index):
            value = self.reader[index]
            reads.append((self.key, value.numel()))
            return value

    monkeypatch.setattr(CheckpointStore, "reader", lambda self, key: Observed(key, original(self, key)))
    receipt = load_checkpoint(model, specs, bindings, mapping, tmp_path)
    assert reads == [("target", 16)] and receipt.stage_filtered == ("other",)
    assert torch.equal(model.get_parameter("target"), source[4:])


def test_ambient_device_does_not_change_cpu_source_and_converter_contract(tmp_path):
    source = torch.arange(16, dtype=torch.bfloat16).reshape(8, 2)
    save_file({"source": source}, str(tmp_path / "model.safetensors"))
    spec = LocalSpec("target", (8, 2), col(), 0, ((4, 8),), "bf16", 2)
    model, specs, bindings, mapping = _single(
        (8, 2), spec, WeightConverter("source", "target", [AddScalar(1, dtype=torch.float32)])
    )
    with torch.device("meta"):
        load_checkpoint(model, specs, bindings, mapping, tmp_path)
        assert torch.empty(()).device.type == "meta"
    assert torch.equal(model.get_parameter("target"), (source[4:].float() + 1).bfloat16())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("failure", ["shape", "missing_output", "extra_output", "dtype", "device"])
def test_invalid_converter_output_refuses_before_group_writes(tmp_path, failure):
    class Invalid(ConversionOps):
        def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
            value = input_dict[source_patterns[0]][0]
            if failure == "shape":
                value = value[:1]
            if failure == "dtype":
                value = value.int()
            if failure == "device":
                value = value.to("meta")
            if failure == "missing_output":
                return {}
            result = {target_patterns[0]: value}
            if failure == "extra_output":
                result["extra"] = value
            return result

    save_file({"source": torch.zeros(4, 2)}, str(tmp_path / "model.safetensors"))
    spec = LocalSpec("target", (4, 2), replicated(), None, ((0, 4),), "fp32", 1)
    model, specs, bindings, mapping = _single((4, 2), spec, WeightConverter("source", "target", [Invalid()]))
    with torch.no_grad():
        model.get_parameter("target").fill_(99)
    with pytest.raises(ValueError, match="full logical shape|outputs|ordinary CPU floating"):
        load_checkpoint(model, specs, bindings, mapping, tmp_path)
    assert torch.equal(model.get_parameter("target"), torch.full((4, 2), 99.0))


def test_hf_chunk_expands_config_driven_targets_and_preserves_layer_indices(tmp_path):
    config = PretrainedConfig.from_dict({"num_parts": 2})
    inventory = Inventory(
        {
            f"layers.12.part.{index}.weight": LogicalTensor(
                f"layers.12.part.{index}.weight", (2, 2), "fp32", replicated()
            )
            for index in range(2)
        }
    )
    converter = WeightConverter(
        r"\.packed\.weight$", ".part.*.weight", [Chunk(dim=0, num_shards_attribute="num_parts")]
    )
    # A ModuleDict is sufficient: these are CPU tensor-value checks, not a distributed forward.
    model = nn.Module()
    model.layers = nn.ModuleDict({"12": nn.Module()})
    model.layers["12"].part = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(2)])
    specs = {name: LocalSpec(name, (2, 2), replicated(), None, ((0, 2),), "fp32", 1) for name in inventory}
    bindings = tuple(TensorBinding(name, name, "parameter") for name in specs)
    source = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    save_file({"layers.12.packed.weight": source}, str(tmp_path / "model.safetensors"))
    load_checkpoint(model, specs, bindings, CheckpointMapping((converter,), inventory, config), tmp_path)
    for index in range(2):
        assert torch.equal(model.get_parameter(f"layers.12.part.{index}.weight"), source[index * 2 : (index + 1) * 2])


def test_hf_snapshot_and_local_directory_share_loading(tmp_path, monkeypatch):
    model, specs, bindings, weights, mapping = _fixture()
    save_file({"tokens": weights.pop("tokens")}, str(tmp_path / "part-1.safetensors"))
    save_file(weights, str(tmp_path / "part-2.safetensors"))
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path)

    hub = ModuleType("huggingface_hub")
    monkeypatch.setattr(hub, "snapshot_download", snapshot_download, raising=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    remote = load_checkpoint(model, specs, bindings, mapping, "author/checkpoint", revision="commit-sha")
    local = load_checkpoint(model, specs, bindings, mapping, tmp_path)
    assert remote == local
    assert calls == [
        {
            "repo_id": "author/checkpoint",
            "revision": "commit-sha",
            "allow_patterns": ["*.safetensors", "*.safetensors.index.json"],
        }
    ]


def test_weight_module_requires_hf_conversion_api_and_receives_config(monkeypatch):
    model, _, _, _, mapping = _fixture()
    config = PretrainedConfig()
    module = ModuleType("weight_fixture.weight")
    seen = []

    def factory(value):
        seen.append(value)
        return list(mapping.transforms)

    monkeypatch.setattr(module, "checkpoint_conversion_mapping", factory, raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    source = ModelSource("weight_fixture")
    resolved = resolve_checkpoint_conversion_mapping(source, config, model, mapping.inventory)
    assert resolved.config is config and seen == [config] and resolved.transforms == mapping.transforms
    monkeypatch.setattr(module, "checkpoint_conversion_mapping", lambda _: {"target": "source"})
    with pytest.raises(ModelSourceError, match="HF WeightRenaming/WeightConverter"):
        resolve_checkpoint_conversion_mapping(source, config, model, mapping.inventory)
    monkeypatch.delattr(module, "checkpoint_conversion_mapping")
    monkeypatch.setattr(module, "weight_map", lambda _: mapping, raising=False)
    with pytest.raises(ModelSourceError, match="must define checkpoint_conversion_mapping"):
        resolve_checkpoint_conversion_mapping(source, config, model, mapping.inventory)


@pytest.mark.parametrize("failure", ["missing", "unknown", "shape", "alias", "duplicate", "converter_source"])
def test_invalid_checkpoint_or_binding_refuses(tmp_path, failure):
    model, specs, bindings, weights, mapping = _fixture()
    match = "Checkpoint key mismatch"
    if failure == "missing":
        del weights["bias"]
    elif failure == "unknown":
        weights["unrecognized"] = torch.zeros(1)
    elif failure == "shape":
        weights["tokens"] = torch.zeros((3, 2))
        match = "full logical shape"
    elif failure == "alias":
        model.alias = nn.Parameter(torch.empty_like(model.head))
        match = "local tied aliases"
    elif failure == "duplicate":
        weights["offset"] = weights["bias"].clone()
        match = "Multiple checkpoint"
    else:
        mapping = CheckpointMapping(
            (WeightConverter(["tokens", "absent"], "embedding.weight", [Concatenate()]), *mapping.transforms[1:]),
            mapping.inventory,
            ignored_patterns=mapping.ignored_patterns,
        )
        match = "missing converter sources"
    save_file(weights, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match=match):
        load_checkpoint(model, specs, bindings, mapping, tmp_path)
