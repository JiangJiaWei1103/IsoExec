"""HF exports reload through an independent packing oracle; failed writers drain the stream."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from isoexec import api
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.runtimes import parallel as P
from isoexec.runtimes.megatron.hf_export import (
    HFRepacker,
    save_hf_weights,
)
from isoexec.runtimes.tests.test_shard_names_cpu import (
    _direct_load,
    _hf_state,
    _meta,
    _random_logical,
    _trivial,
)
from isoexec.tests.incumbent import shard as incumbent_shard


def test_glm_export_preserves_all_latent_and_expert_weights_and_fp32_router_bias():
    from isoexec.models.tests.test_glm4_7_flash_cpu import HF
    from isoexec.models.glm4_7_flash import config_from_hf, hf_key_to_logical
    from isoexec.schema import torch_dtype
    cfg = config_from_hf(HF)
    repacker = HFRepacker(cfg, {})
    values = {name: torch.full(spec.shape, 0.031251, dtype=torch_dtype(spec.dtype))
              for name, spec in repacker.table.items()}
    exported = {}
    for name in reversed(tuple(values)):
        key, value = repacker.add(name, values[name])
        exported[key] = value
    repacker.finish()
    assert len(exported) == len(values)
    for key, value in exported.items():
        logical, = hf_key_to_logical(key, repacker.dialect)
        assert torch.equal(value, values[logical])
        assert value.dtype == values[logical].dtype
    bias = exported['model.layers.1.mlp.gate.e_score_correction_bias']
    assert bias.dtype == torch.float32
    assert not torch.equal(bias, bias.bfloat16().float())


@pytest.mark.parametrize("kind", ["tiny_moe", "tiny_dense"])
def test_repacking_roundtrip_independent_loader(kind):
    cfg = tiny_configs()[kind]
    logical = _random_logical(cfg)
    # Exactly representable zero-centered values make parameter-byte equality meaningful too.
    for name, tensor in logical.items():
        if name.endswith(".out_norm"):
            tensor.fill_(0.125)
    expected_hf = _hf_state(cfg, logical)
    for name, tensor in list(expected_hf.items()):
        if name.endswith("conv1d.weight"):
            expected_hf[name] = tensor.unsqueeze(1)
    repacker = HFRepacker(cfg, {name: t.shape for name, t in expected_hf.items()})
    exported = {}
    # Deliberately interleave/reverse members, including multiple pending recipes.
    for name in reversed(sorted(logical)):
        item = repacker.add(name, logical[name])
        if item is not None:
            exported[item[0]] = item[1]
    repacker.finish()
    for name, expected in expected_hf.items():
        assert exported[name].shape == expected.shape
        # Routers are held fp32: preserve their actual trained values on export.
        if not name.endswith("gate.weight"):
            assert torch.equal(exported[name], expected), name
    # The independent oracle expects logical conv shapes; the real loader accepts HF's singleton.
    direct_hf = {
        n: t.squeeze(1) if n.endswith("conv1d.weight") else t
        for n, t in exported.items()
    }
    model = _direct_load(
        cfg, direct_hf, incumbent_shard.materialize(incumbent_shard.shard_meta(_meta(cfg), _trivial()), "cpu")
    )
    assert set(exported) == {hf for _, hf in repacker.dialect.renames}
    for name, tensor in model.named_parameters():
        assert torch.equal(tensor, logical[name]), name


def test_zero_centered_export_preserves_effective_gamma():
    cfg = tiny_configs()["tiny_moe"]
    repacker = HFRepacker(cfg, {})
    name = next(n for n in repacker.members if n.endswith(".out_norm"))
    value = torch.full(
        repacker.table[name].shape, 2.0**-30, dtype=torch.bfloat16, device="cpu"
    )
    _, gamma = repacker.add(name, value)
    assert gamma.dtype == torch.float32
    assert torch.equal(gamma, value.float() + 1.0)
    # The inverse cannot encode every zero-centered carrier bit near one; effective gamma is exact.
    restored = (gamma - 1.0).to(torch.bfloat16)
    assert torch.equal(restored.float() + 1.0, gamma)


def test_names_shape_and_incomplete_stream_refuse():
    repacker = HFRepacker(tiny_configs()["tiny_moe"], {})
    scalar = torch.zeros((), dtype=torch.bfloat16, device="cpu")
    with pytest.raises(ValueError, match="unknown or repeated"):
        repacker.add("wrong", scalar)
    with pytest.raises(ValueError, match="hf_export.shape"):
        repacker.add("lm.embed.weight", scalar)
    with pytest.raises(ValueError, match="incomplete stream"):
        repacker.finish()


def test_wrong_held_dtype_is_not_silently_cast():
    repacker = HFRepacker(tiny_configs()["tiny_moe"], {})
    tensor = torch.zeros(
        repacker.table["lm.embed.weight"].shape, dtype=torch.float32, device="cpu"
    )
    with pytest.raises(ValueError, match="hf_export.dtype: lm.embed.weight"):
        repacker.add("lm.embed.weight", tensor)


@pytest.mark.parametrize("fail", [False, True])
def test_writer_shards_and_drains_on_error(tmp_path, monkeypatch, fail):
    cfg = tiny_configs()["tiny_moe"]
    logical = _random_logical(cfg)
    source = tmp_path / "source"
    source.mkdir()
    save_file(_hf_state(cfg, logical), str(source / "model.safetensors"))
    # No `cfg` on the model: the export takes the CARRIER config from its caller, which is what
    # lets a component-tier model -- whose own `cfg` is its family config -- be exported at all.
    model = SimpleNamespace(placement=_trivial())
    consumed = []

    def stream(*args, **kwargs):
        if fail:
            yield "invalid", torch.zeros((), dtype=torch.bfloat16, device="cpu")
        for name, tensor in logical.items():
            consumed.append(name)
            yield name, tensor

    monkeypatch.setattr(api, "weights", stream)
    output = tmp_path / "export"
    if fail:
        with pytest.raises(RuntimeError, match="unknown or repeated"):
            save_hf_weights(model, output, source, cfg=cfg, shard_bytes=1024)
        assert not (output / "model.safetensors.index.json").exists()
    else:
        save_hf_weights(model, output, source, cfg=cfg, shard_bytes=1024)
        index = json.loads((output / "model.safetensors.index.json").read_text())
        actual = {}
        for filename in set(index["weight_map"].values()):
            actual.update(load_file(output / filename))
        assert set(actual) == set(index["weight_map"])
        assert index["metadata"]["total_size"] == sum(
            t.numel() * t.element_size() for t in actual.values()
        )
        assert len(set(index["weight_map"].values())) > 1
    assert consumed == list(logical)
    assert not list(output.glob(".hf-export-*"))
