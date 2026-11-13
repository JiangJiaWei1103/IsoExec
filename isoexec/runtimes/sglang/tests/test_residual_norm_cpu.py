"""The engine-only add/norm rewrite preserves graph outputs, weights and adjoints."""

import json
import operator
from pathlib import Path

import pytest
import torch
from torch import fx, nn

from isoexec.core.bindings import BoundOp
from isoexec.nn import RMSNorm
from isoexec.runtimes.sglang._residual_norm import fuse_add_rms_norm


def _body(width=2048, *, alpha=False, kwargs=False, checked=False, device="cpu"):
    root = nn.Module()
    root.norm = RMSNorm(hidden=width, device=device)
    root.norm.weight.data.fill_(0.5)
    calls = []

    def plain(x, w, eps):
        calls.append("plain")
        # The CPU proof is about graph transport. GPU tests compare the actual
        # width-fixed SM90 recipe and its existing fused kernel.
        return (x.float() * (w.float() + 1)).bfloat16()

    def fused(x, residual, w, eps):
        calls.append("fused")
        h = x + residual
        return plain(h, w, eps), h

    plain.add_rms_norm = fused
    root.norm.site = "body.norm"
    root.norm.slots.norm = BoundOp("norms.rms.pre_attn", "sm90_rms_v1", 1,
                                  "ops.norms.norms_sm90", {}, plain)
    graph = fx.Graph()
    x, residual = graph.placeholder("x"), graph.placeholder("residual")
    for node in (x, residual):
        node.meta["val"] = torch.empty(3, width, device="meta", dtype=torch.bfloat16)
    add = graph.call_function(torch.ops.aten.add.Tensor, (x, residual), {"alpha": 2} if alpha else {})
    add.meta["val"] = torch.empty(3, width, device="meta", dtype=torch.bfloat16)
    normalized = (graph.call_module("norm", kwargs={"x": add}) if kwargs else
                  graph.call_module("norm", (add,)))
    normalized.meta["val"] = torch.empty(3, width, device="meta", dtype=torch.bfloat16)
    y = normalized
    if checked:
        from isoexec.compiler.capture.export_normalize import _checked_output

        y = graph.call_function(_checked_output, (normalized, torch.bfloat16, "norm", (3, width),
                                (width, 1), torch.device(device), (add,)))
        y.meta = dict(normalized.meta)
    graph.output((y, add))
    return fx.GraphModule(root, graph), calls


@pytest.mark.parametrize("width", [2048, 5120])
@pytest.mark.parametrize("checked", [False, True])
def test_forward_namespace_and_owned_outputs(monkeypatch, width, checked):
    body, calls = _body(width, checked=checked)
    x, residual = (torch.randn(3, width).bfloat16() for _ in range(2))
    parameters = dict(body.named_parameters(remove_duplicate=False))
    with torch.no_grad():
        expected = body(x, residual)
        monkeypatch.setenv("ISOEXEC_SGLANG_FUSE_ADD_RMS", "1")
        assert fuse_add_rms_norm(body) == 1
        assert fuse_add_rms_norm(body) == 0
        calls.clear()
        got = body(x, residual)
    assert calls == ["fused", "plain"]
    for a, b in zip(got, expected):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert dict(body.named_parameters(remove_duplicate=False)).keys() == parameters.keys()
    assert body.norm.weight is parameters["norm.weight"]
    assert not torch._C._is_alias_of(got[0], got[1])
    saved = tuple(t.clone() for t in got)
    with torch.no_grad():
        body(x + 1, residual - 2)
    assert all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(got, saved))


def test_backward_uses_the_original_separate_operations(monkeypatch):
    body, calls = _body()
    reference, _ = _body()
    monkeypatch.setenv("ISOEXEC_SGLANG_FUSE_ADD_RMS", "1")
    assert fuse_add_rms_norm(body) == 1
    x, residual = (torch.randn(3, 2048).bfloat16().requires_grad_() for _ in range(2))
    a, b = (t.detach().clone().requires_grad_() for t in (x, residual))
    got = body(x, residual)
    expected = reference(a, b)
    calls.clear()
    gradients = torch.autograd.grad(got[0].float().sum() + got[1].float().sum(), (x, residual, body.norm.weight))
    wanted = torch.autograd.grad(expected[0].float().sum() + expected[1].float().sum(),
                                (a, b, reference.norm.weight))
    assert "fused" not in calls
    for g, r in zip(gradients, wanted):
        assert torch.equal(g.view(torch.int16), r.view(torch.int16))


@pytest.mark.parametrize("case", ["flag", "width", "dtype", "alpha", "kwargs", "hooks", "binding"])
def test_unqualified_graph_stays_unchanged(monkeypatch, case):
    body, _ = _body(width=128 if case == "width" else 2048, alpha=case == "alpha", kwargs=case == "kwargs")
    monkeypatch.setenv("ISOEXEC_SGLANG_FUSE_ADD_RMS", "0" if case == "flag" else "1")
    if case == "dtype":
        for node in body.graph.nodes:
            if isinstance(node.meta.get("val"), torch.Tensor):
                node.meta["val"] = node.meta["val"].float()
    if case == "hooks":
        body.norm.register_forward_hook(lambda *args: None)
    if case == "binding":
        body.norm.slots.norm = lambda x, w, eps: x
    before = str(body.graph)
    assert fuse_add_rms_norm(body) == 0
    assert str(body.graph) == before


def test_weight_updates_use_the_original_registered_norm(monkeypatch):
    body, _ = _body()
    monkeypatch.setenv("ISOEXEC_SGLANG_FUSE_ADD_RMS", "1")
    assert fuse_add_rms_norm(body) == 1
    assert body.norm.forward.__self__ is body.norm
    x, residual = (torch.ones(3, 2048, dtype=torch.bfloat16) for _ in range(2))
    with torch.no_grad():
        before = body(x, residual)[0]
        body.norm.weight.data.fill_(1.5)
        after = body(x, residual)[0]
    assert torch.equal(before, torch.full_like(before, 3.0))
    assert torch.equal(after, torch.full_like(after, 5.0))
    assert all(node.target is not operator.add for node in body.graph.nodes if node.op == "call_function")


def test_actual_captured_qwen_graph_keeps_component_checks_and_weight_names(monkeypatch):
    from isoexec.compiler.capture.capture import capture
    from isoexec.compiler.capture.export_normalize import _checked_output
    from isoexec.compiler.source import ModelSource
    from isoexec.compiler.text import text_inputs

    config = Path(__file__).resolve().parents[3] / "models/qwen3_5/tests/fixtures/qwen3_5_0_8b.json"
    raw = json.loads(config.read_text())
    raw["text_config"].update(hidden_size=2048, intermediate_size=128, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"], num_attention_heads=8, num_key_value_heads=2,
        head_dim=256, linear_num_key_heads=4, linear_num_value_heads=8)
    author = ModelSource("isoexec.models.qwen3_5").build_meta(raw).eval()
    sample = text_inputs(author, device=torch.device("cpu"), max_tokens=8, profile="engine")
    body = capture(author, sample.args, sample.kwargs, dynamic_shapes=sample.dynamic_shapes,
                   root_layouts=sample.root_layouts, seq=sample.seq).program
    parameters = dict(body.named_parameters())
    checks = sum(node.target is _checked_output for node in body.graph.nodes if node.op == "call_function")
    for module in body.modules():
        if type(module) is RMSNorm:
            def plain(x, w, eps):return x.clone()
            plain.add_rms_norm = lambda x, r, w, eps: ((x+r).clone(), x+r)
            module.slots.norm = BoundOp("norms.rms."+module.role, "sm90_rms_v1", 1,
                                        "ops.norms.norms_sm90", {}, plain)
    monkeypatch.setenv("ISOEXEC_SGLANG_FUSE_ADD_RMS", "1")
    assert fuse_add_rms_norm(body) == 4
    assert checks == sum(node.target is _checked_output for node in body.graph.nodes if node.op == "call_function")
    assert dict(body.named_parameters()).keys() == parameters.keys()
    assert all(body.get_parameter(path) is param for path, param in parameters.items())
    body.graph.lint()
