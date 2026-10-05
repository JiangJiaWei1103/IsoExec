"""The public V2 source path executes authored dataflow without V1 routing."""

import importlib
from pathlib import Path
import sys

import pytest
from safetensors.torch import save_file
import torch

from isoexec import api
from isoexec.model.v2 import ModelSource
from isoexec.model.v2.build import EagerV2Model
from isoexec.model.v2.capture import capture
from isoexec.model.v2.identity import authored_identity
from isoexec.checks.config import config_snapshot
from isoexec.model.v2.text import text_inputs
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement


def test_public_source_build_loads_authored_module_and_preserves_gradients(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch):
    package = tmp_path / "public_v2_model"
    package.mkdir()
    (package / "config.py").write_text(
        "from types import SimpleNamespace\n"
        "def build_config(raw): return SimpleNamespace(**raw)\n"
    )
    (package / "model.py").write_text(
        "from torch import nn\n"
        "import isoexec.nn as inn\n"
        "import torch\n"
        "VALUE = 0.25\n"
        "class Block(nn.Module):\n"
        "    def __init__(self, hidden):\n"
        "        super().__init__()\n"
        "        self.norm = inn.RMSNorm(hidden=hidden)\n"
        "        self.ffn = inn.MLP(hidden=hidden, intermediate=hidden * 2)\n"
        "    def forward(self, x, seq): return x + self.ffn(self.norm(x), seq)\n"
        "class Model(nn.Module):\n"
        "    def __init__(self, cfg):\n"
        "        super().__init__()\n"
        "        self.embed = inn.Embedding(vocab=cfg.vocab, hidden=cfg.hidden)\n"
        "        self.bias_tensor = torch.tensor([VALUE], dtype=torch.bfloat16, device='cpu')\n"
        "        self.blocks = nn.ModuleList([Block(cfg.hidden), Block(cfg.hidden)])\n"
        "        self.head = inn.LMHead(vocab=cfg.vocab, hidden=cfg.hidden, tied_to=self.embed.weight)\n"
        "    def forward(self, input_ids, seq, *, factor=0.5):\n"
        "        x = self.embed(input_ids)\n"
        "        for block in self.blocks: x = block(x, seq)\n"
        "        return self.head(x * factor + self.bias_tensor)\n"
    )
    (package / "weight.py").write_text(
        "from isoexec.models.v2 import WeightMap\n"
        "def weight_map(model): return WeightMap({name: name for name, _ in model.named_parameters()})\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    source = ModelSource(package.name)
    raw = {"hidden": 16, "vocab": 32}
    logical = source.build_meta(raw)
    generator = torch.Generator().manual_seed(103)
    checkpoint = tmp_path / "model.safetensors"
    save_file({name: (torch.randn(parameter.shape, generator=generator) * 0.04).bfloat16()
               for name, parameter in logical.named_parameters()}, str(checkpoint))

    def no_v1(*args: object, **kwargs: object):
        pytest.fail("V2 source was routed through V1 checkpoint configuration")

    monkeypatch.setattr(api, "_config_of", no_v1)
    try:
        built = api.build(source, host="eager", raw_config=raw, checkpoint=str(checkpoint),
                          placement=trivial_placement(), device="cpu", op_table=OpTable(mode="reference"))
        assert isinstance(built, EagerV2Model)
        assert not hasattr(built.stage, "cfg")
        assert api.names(built) == tuple(sorted(name for name, _ in logical.named_parameters()))
        assert api.handshake(built)["model_api_version"] == 2
        assert api.handshake(built)["coverage"]["complete"] is True
        engine_examples = text_inputs(logical.eval(), device="cpu", max_tokens=48, profile="engine")
        engine_capture = capture(logical, engine_examples.args, engine_examples.kwargs,
                                 dynamic_shapes=engine_examples.dynamic_shapes)
        identity, identity_document = authored_identity(source, raw, engine_capture, config_snapshot(logical).digest)
        assert identity == api.handshake(built)["source_identity"]
        assert api.handshake(built)["definition_identity"] == identity_document["definition_identity"]
        # A helper is part of the installed author package even when role bytes
        # and this particular captured graph remain unchanged.
        helper = package / "helper.py"
        helper.write_text("COEFFICIENT = 0.5\n")
        package_identity, package_document = authored_identity(source, raw, engine_capture,
                                                               config_snapshot(logical).digest)
        assert package_identity != identity
        assert package_document["definition_identity"]["semantic_graph"] == identity_document["definition_identity"]["semantic_graph"]
        helper.unlink()
        assert authored_identity(source, raw, engine_capture, config_snapshot(logical).digest)[0] == identity
        # Export can retain an immutable singleton constant with non-unit
        # stride. Logical constant bytes and source identity stay unchanged.
        constant_nodes = [node for node in engine_capture.program.graph.nodes if node.op == "get_attr"
                          and isinstance(getattr(engine_capture.program, str(node.target), None), torch.Tensor)]
        constant = next(node for node in constant_nodes
                        if getattr(engine_capture.program, str(node.target)).shape == (1,))
        original_constant = getattr(engine_capture.program, str(constant.target))
        replacement = torch.empty(2, dtype=original_constant.dtype)[::2]
        replacement.copy_(original_constant)
        setattr(engine_capture.program, str(constant.target), replacement)
        assert replacement.stride() == (2,) and replacement.is_contiguous()
        assert authored_identity(source, raw, engine_capture, config_snapshot(logical).digest)[0] == identity
        setattr(engine_capture.program, str(constant.target), original_constant)
        changed = capture(logical, engine_examples.args, {"factor": 0.75})
        changed_identity, _ = authored_identity(source, raw, changed, config_snapshot(logical).digest)
        assert changed_identity != identity
        from isoexec.checks import Refusal

        wrong_source = {**api.handshake(built), "source_identity": changed_identity}
        with pytest.raises(Refusal, match="source_identity"):
            api.check(built, wrong_source)
        monkeypatch.setattr(sys.modules[package.name + ".model"], "VALUE", 0.5)
        other = source.build_meta(raw).eval()
        other_examples = text_inputs(other, device="cpu", max_tokens=48, profile="engine")
        other_capture = capture(other, other_examples.args, other_examples.kwargs,
                                dynamic_shapes=other_examples.dynamic_shapes)
        constant_identity, _ = authored_identity(source, raw, other_capture, config_snapshot(other).digest)
        assert constant_identity != identity  # Same role files and declarations, different lifted bytes.
        examples = text_inputs(logical, device="cpu", max_tokens=32)
        ids, seq = examples.args
        logits = built(input_ids=ids.int(), seq=seq)
        assert logits.shape == (ids.numel(), 32) and logits.dtype == torch.float32
        logits.square().mean().backward()
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in built.parameters())
        assert built.stage.get_parameter("embed.weight") is built.stage.get_parameter("head.weight")
        with pytest.raises(ValueError, match="specialized scalar"):
            built(ids, seq, factor=0.75)
        with pytest.raises(ValueError, match="int32.*int64"):
            built(ids.float(), seq)
        dst = trivial_placement()
        exported = [(name, tensor.clone()) for name, tensor in api.weights(built, dst=dst)]
        assert api.load(built, exported) == len(exported)
        torch.testing.assert_close(built(ids, seq), logits, rtol=0, atol=0)
    finally:
        for name in tuple(sys.modules):
            if name == package.name or name.startswith(package.name + "."):
                sys.modules.pop(name)
