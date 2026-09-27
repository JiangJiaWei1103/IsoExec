"""Reporting outputs must not retain checkpoint closures across microbatches."""
from contextlib import nullcontext
import gc
from types import SimpleNamespace
import weakref

import pytest
import torch

pytest.importorskip("verl.utils")
pytest.importorskip("megatron.core")

from megatron.core.tensor_parallel import random as checkpoint
from verl.utils.metric import AggregationType, Metric
from verl.workers.engine.megatron import transformer_impl
from verl.workers.engine.megatron.transformer_impl import MegatronEngineWithLMHead

from isoexec.integrations.verl.megatron import IsoExecMegatronEngine
from isoexec.runtimes.megatron.host import IsoExecModel


def engine():
    value = IsoExecMegatronEngine.__new__(IsoExecMegatronEngine)
    value.engine_config = SimpleNamespace(dynamic_context_parallel=False)
    value.tf_config = SimpleNamespace(calculate_per_token_loss=False)
    value.get_data_parallel_group = lambda: None
    return value


def test_reporting_releases_checkpoint_aux_without_changing_native_loss_or_gradient(monkeypatch):
    # Exercise MCore's real checkpoint and IsoExec's real span closure on CPU;
    # only CUDA RNG bookkeeping is unnecessary for these deterministic layers.
    monkeypatch.setattr(checkpoint, "_get_all_rng_states", lambda: (None, None, None))
    monkeypatch.setattr(checkpoint, "_set_all_rng_states", lambda *args: None)
    monkeypatch.setattr(checkpoint, "_fork_rng", nullcontext)
    worker = engine()
    layers, microbatches = 3, 4

    def legacy_span(layer, aux):
        # Negative control: the former span closure held the whole shared aux
        # dictionary even though recomputation uses a fresh dictionary.
        calls = 0

        def forward(value):
            nonlocal calls
            calls += 1
            return layer(value, None, aux if calls == 1 else {})

        return forward

    def run(postprocess, *, keep_aux):
        refs, reports, gradients, losses, retained = [], [], [], [], []
        host = SimpleNamespace(last_aux=None)

        def microbatch():
            aux = {}
            host.last_aux = aux
            x = torch.arange(1., 9., device="cpu", requires_grad=True)
            h = x
            for index in range(layers):
                def layer(value, seq, collected, key=index):
                    scores = torch.ones((32, 256), device="cpu")
                    collected[key] = scores
                    if not torch.is_grad_enabled():
                        refs.append(weakref.ref(scores))
                    return value * 0.75
                span = legacy_span(layer, aux) if keep_aux else IsoExecModel._span_fn(None, [layer], None, aux)
                h = checkpoint.checkpoint(span, False, h)
            offsets = torch.tensor([0, h.numel()], device="cpu")
            output = {"log_probs": torch.nested.nested_tensor_from_jagged(h, offsets)}

            def loss_function(model_output, data, dp_group):
                loss = model_output["log_probs"].values().square().sum()
                return loss, {"loss_metric": Metric(AggregationType.SUM, loss)}

            loss, report = postprocess(worker, output, {"input_ids": x, "num_micro_batch": microbatches},
                                       False, loss_function)
            reports.append(report)
            losses.append(loss.detach().clone())
            loss.backward()
            gradients.append(x.grad.clone())

        for _ in range(microbatches):
            microbatch()
            gc.collect()
            retained.append(sum(ref() is not None for ref in refs))
        values = [item["model_output"]["log_probs"].values().detach().clone() for item in reports]
        metrics = [item["metrics"]["loss_metric"].values for item in reports]
        reports.clear()
        host.last_aux = None
        gc.collect()
        assert not any(ref() is not None for ref in refs)
        return retained, values, gradients, losses, metrics

    # Current verl also detaches its reports. Keep that real path covered, then
    # reconstruct the old graph-retaining boundary explicitly for the negative
    # control; relying on an upstream memory leak makes this regression version-
    # dependent. Native loss construction/scaling and real MCore checkpointing
    # are unchanged in both paths.
    native = run(MegatronEngineWithLMHead.postprocess_micro_batch_func, keep_aux=True)
    assert native[0] == [layers] * microbatches
    with monkeypatch.context() as legacy_reporting:
        legacy_reporting.setattr(transformer_impl, "detach_tree", lambda value: value)
        control = run(MegatronEngineWithLMHead.postprocess_micro_batch_func, keep_aux=True)
        assert control[0] == [layers * count for count in range(1, microbatches + 1)]
        for postprocess, keep_aux in (
            (MegatronEngineWithLMHead.postprocess_micro_batch_func, False),  # core fix alone
            (IsoExecMegatronEngine.postprocess_micro_batch_func, True),  # reporting fix alone
            (IsoExecMegatronEngine.postprocess_micro_batch_func, False),  # both boundaries
        ):
            fixed = run(postprocess, keep_aux=keep_aux)
            # The model exposes its most recent aux, but prior microbatches die.
            assert fixed[0] == [layers] * microbatches
            for expected_group, actual_group in zip(control[1:4], fixed[1:4]):
                assert all(torch.equal(expected, actual) for expected, actual in zip(expected_group, actual_group))
            assert control[4] == fixed[4]
            assert all(gradient.count_nonzero() == gradient.numel() for gradient in fixed[2])

    for expected_group, actual_group in zip(control[1:4], native[1:4]):
        assert all(torch.equal(expected, actual) for expected, actual in zip(expected_group, actual_group))
    assert control[4] == native[4]


def test_forward_only_reporting_keeps_values_without_loss_graph():
    worker = engine()
    values = torch.tensor([1., 2.], device="cpu", requires_grad=True)
    offsets = torch.tensor([0, 2], device="cpu")
    output = {"log_probs": torch.nested.nested_tensor_from_jagged(values, offsets)}
    loss, report = worker.postprocess_micro_batch_func(output, {"input_ids": values}, True, None)
    actual = report["model_output"]["log_probs"]
    assert torch.equal(actual.values(), values)
    assert not actual.requires_grad and actual.grad_fn is None
    assert not loss.requires_grad and report["metrics"] == {}
