"""Capture input binding, trace resets and temporary-object lifetimes."""

import gc
import importlib
import weakref
from typing import Any

import pytest
import torch
from torch.utils import _pytree as pytree

import isoexec.nn as inn
from isoexec.model.v2.capture import capture
from isoexec.model.v2.export_boundary import CaptureSession
from isoexec.model.v2.tests.test_capture_cpu import Model, example_inputs
from isoexec.model.v2.tests.test_output_contract_cpu import _equal, _fill, _gradients
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement


def test_begin_resets_calls_without_replacing_input_description():
    model = Model()
    session = CaptureSession(model, example_inputs())
    description = {name: getattr(session, name) for name in
                   ("signature", "names", "example_values", "leaf_paths", "tree_spec")}
    first = session.begin(session.example_values)
    session.enter("units.0", type(model.units[0]), model.units[0])
    assert session.calls and session.active and session.counts and session.module_states

    second = session.begin(session.example_values)
    assert not session.calls and not session.active and not session.counts and not session.module_states
    assert first[1] is not second[1]
    assert session.roots == {id(second[1]): 1}
    for name, value in description.items():
        assert getattr(session, name) is value


class CallingConventionModel(Model):
    def forward(self, input_ids, /, *scales, seq, factor=1.0, **offsets):
        return super().forward(input_ids, seq, factor=factor + sum(scales) + sum(offsets.values()))


@pytest.mark.parametrize("explicit_factor", [False, True], ids=["default", "keyword"])
def test_capture_preserves_positional_keyword_and_variadic_arguments(explicit_factor: bool):
    model = CallingConventionModel(device="cpu")
    _fill(model)
    ids, seq = example_inputs()
    args = (ids, 0.25, 0.5)
    kwargs: dict[str, Any] = {"seq": seq, "offset": 0.125}
    if explicit_factor:
        kwargs["factor"] = 2.0
    graph = capture(model, args, kwargs)
    inn.place(model, trivial_placement(), op_table=OpTable(mode="reference"))
    expected, expected_gradients = _gradients(model, lambda: model(*args, **kwargs))
    actual, actual_gradients = _gradients(model, lambda: graph.program(*args, **kwargs))
    _equal(actual, expected)
    assert actual_gradients.keys() == expected_gradients.keys()
    for name in expected_gradients:
        _equal(actual_gradients[name], expected_gradients[name])


def test_normalized_program_releases_session_and_example_tensors(monkeypatch: pytest.MonkeyPatch):
    sessions: list[weakref.ReferenceType[CaptureSession]] = []

    def session(*args: Any, **kwargs: Any) -> CaptureSession:
        created = CaptureSession(*args, **kwargs)
        sessions.append(weakref.ref(created))
        return created

    monkeypatch.setattr(importlib.import_module("isoexec.model.v2.capture"), "CaptureSession", session)

    def build():
        args = example_inputs()
        graph = capture(Model(), args)
        tensors = [weakref.ref(value) for value in pytree.tree_leaves(args) if isinstance(value, torch.Tensor)]
        return graph, tensors

    graph, tensors = build()
    gc.collect()
    assert graph.program.graph.nodes
    assert len(sessions) == 1 and sessions[0]() is None
    assert tensors and all(tensor() is None for tensor in tensors)
