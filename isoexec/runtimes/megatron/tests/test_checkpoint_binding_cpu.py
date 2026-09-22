"""Late checkpoint installation must reach the host's recompute closures."""

import os
import subprocess
import sys
import textwrap


def test_host_import_before_recompute_install_preserves_forward_scope(tmp_path):
    # A fresh process reproduces the import order without retaining global install hooks.
    program = textwrap.dedent("""
        from types import MethodType, SimpleNamespace
        import torch
        from torch.utils.checkpoint import checkpoint as cpu_checkpoint
        from megatron.core import tensor_parallel
        from megatron.core.tensor_parallel import random

        def checkpoint(function, distribute_saved_activations, *args):
            assert not distribute_saved_activations
            return cpu_checkpoint(function, *args, use_reentrant=True, preserve_rng_state=False)

        random.checkpoint = tensor_parallel.checkpoint = checkpoint
        from isoexec.runtimes.megatron import host
        from isoexec.ops.mm import mm_fwd_scope as scope

        # Only the RNG/CUDA-specific MCore checkpoint is substituted. The host span
        # and actual installed recompute wrapper run through real CPU autograd.
        host.is_checkpointing = lambda: True
        assert scope.install_recompute_reentry()
        forwards, backwards = [], []

        class Probe(torch.autograd.Function):
            @staticmethod
            def forward(ctx, h):
                ctx.save_for_backward(h)
                forwards.append((scope._in_autograd_graph_task(), scope.use_batch_invariant()))
                return h.square()

            @staticmethod
            def backward(ctx, grad):
                backwards.append(scope.use_batch_invariant())
                h, = ctx.saved_tensors
                return 2 * h * grad

        class Layer(torch.nn.Module):
            def forward(self, h, seq, aux):
                return Probe.apply(h)

        stage = SimpleNamespace(lm=SimpleNamespace(layers=[Layer()]), recompute=True, recompute_span=1)
        stage._span_fn = MethodType(host.IsoExecModel._span_fn, stage)
        h = torch.tensor([2., 3.], requires_grad=True)
        host.IsoExecModel.run_layers(stage, h, None, {}).sum().backward()
        assert forwards == [(False, True), (True, True)], forwards
        assert backwards == [False], backwards
        assert torch.equal(h.grad, torch.tensor([4., 6.]))
        assert getattr(scope._tls, 'recompute', 0) == 0
    """)
    result = subprocess.run(
        [sys.executable, "-B", "-c", program],
        cwd=tmp_path,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
