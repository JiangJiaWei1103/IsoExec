"""Bind Attention and GDN cores to SGLang's native KV pool and to request-pool-keyed GDN state."""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import partial

import torch
from torch import fx, nn

from isoexec.nn import GDN, Attention
from isoexec.nn.inspect import executed_modules
from isoexec.ops.table import OpTable
from isoexec.runtimes.engine_ops import BindingError, engine_resolution, gdn_core_resolution

from ._inputs import StepState

PROVIDER = "runtimes.sglang"
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def decoder_layer_index(site: str) -> int:
    """The global decoder row of a bound site, which SGLang's KV pool maps to its attention buffers."""
    match = _LAYER.search(site + ".")
    if match is None:
        raise BindingError(f"{site}: cannot read the decoder layer index SGLang's KV pool is keyed by")
    return int(match.group(1))


def _gqa_integration():
    from isoexec.ops._dispatch import backend_module

    return backend_module("gqa", "integration")  # the trainer's arch-selected paged core; no reference fallback


def bind_attention_cores(body: fx.GraphModule, *, step: Callable[[], StepState], page_size: int) -> list[int]:
    """Bind every Attention core to SGLang's paged KV pool; returns the decoder rows bound."""
    from sglang.srt.layers.radix_attention import RadixAttention

    layers = []
    for site, module in executed_modules(body, prefix="body"):
        if not isinstance(module, Attention):
            continue
        index = decoder_layer_index(site)
        # The descriptor names the layer to SGLang's pool; its forward is never called.
        descriptor = RadixAttention(module.heads_local, module.head_dim, float(module.scale), module.kv_heads_local,
                                    layer_id=index, prefix=f"{site}.core")
        module.add_module("core", descriptor)
        module.slots.core = engine_resolution("attention.core.gqa", _gqa_integration().PAGED_IMPL,
                                              _paged_core(descriptor, step, page_size), provider=PROVIDER)
        layers.append(index)
    return layers


def cp_global(x: torch.Tensor, state: StepState) -> torch.Tensor:
    """Prefill CP: this rank's zigzag rows -> the batch's global token order (a byte gather)."""
    from sglang.srt.layers.cp.utils import cp_materialize_global_token_order

    return cp_materialize_global_token_order(x, state.forward_batch)


def cp_local(global_out: torch.Tensor, local_rows: int, state: StepState) -> torch.Tensor:
    """Prefill CP: keep this rank's zigzag rows of a global-order result, zero-padding to its local length."""
    from sglang.srt.layers.cp.base import get_cp_strategy

    index = get_cp_strategy().local_q_indices(global_out.shape[0], state.forward_batch).to(global_out.device)
    out = global_out.new_zeros((local_rows, *global_out.shape[1:]))
    out[: index.numel()] = global_out.index_select(0, index)
    return out


def _dcp_kv(rows: torch.Tensor, head_slice: slice, plan) -> torch.Tensor:
    """Decode CP: every key of the step in global order, for this rank's own kv heads, as dense pages."""
    # Each sender owns different tokens but stores the whole DCP group's heads.
    # Slice only after gathering, so every receiver selects its own heads from
    # every token owner (not that owner's head slice).
    local = rows.index_select(0, plan.rows)
    dense = local.new_zeros((plan.total, *local.shape[1:]))
    dense[plan.dest_owned] = local
    gathered = plan.group.all_gather(dense.unsqueeze(0), dim=0)  # [dcp, total, H, D]
    owner = plan.owner.clamp(min=0)
    return gathered[owner, torch.arange(plan.total, device=owner.device)][:, head_slice].contiguous()


def _paged_core(descriptor, step: Callable[[], StepState], page_size: int):
    hq, hk, dim, scale = descriptor.tp_q_head_num, descriptor.tp_k_head_num, descriptor.qk_head_dim, descriptor.scaling
    dv = descriptor.v_head_dim

    def core(q, k, v, cu_seqlens, max_seqlen, scale_arg):
        del cu_seqlens, max_seqlen, scale_arg  # The step state carries this forward's request geometry.
        state = step()
        local_rows = q.shape[0]
        if state.cp_prefill:
            # Every CP rank attends over the whole batch exactly as one rank would, and writes all KV.
            q, k, v = cp_global(q, state), cp_global(k, state), cp_global(v, state)
        count = q.shape[0]
        query, key, value = q.reshape(count, hq, dim), k.reshape(count, hk, dim), v.reshape(count, hk, dv)
        if key.dtype != torch.bfloat16:
            raise BindingError(f"SGLang KV writes require bf16 keys, got {key.dtype}")
        pool, plan = state.kv_pool, state.dcp
        if plan is None:
            pool.set_kv_buffer(descriptor, state.write_loc, key, value)
        else:
            # The pool holds the DCP group's union of kv heads; each rank keeps only the tokens it owns.
            pool.set_kv_buffer(descriptor, state.write_loc, plan.group.all_gather(key, dim=1),
                               plan.group.all_gather(value, dim=1), dcp_kv_mask=plan.write_mask)
        k_rows, v_rows = pool.get_key_buffer(descriptor.layer_id), pool.get_value_buffer(descriptor.layer_id)
        if k_rows.ndim != 3 or k_rows.dtype != torch.bfloat16:
            raise BindingError(f"layer {descriptor.layer_id}: expected bf16 NHD KV rows, got "
                               f"{tuple(k_rows.shape)} {k_rows.dtype}")
        if plan is not None:
            own = slice(plan.rank * hk, (plan.rank + 1) * hk)
            k_rows, v_rows = _dcp_kv(k_rows, own, plan), _dcp_kv(v_rows, own, plan)
        out = q.new_empty((count, hq, dv))
        _gqa_integration().paged_core(
            query, k_rows.reshape(-1, page_size, hk, dim), v_rows.reshape(-1, page_size, hk, dv),
            cu_seqlens_q=state.cu_q, seqused_k=state.seq_lens, block_table=state.block_table,
            max_seqlen_q=state.max_q, max_seqlen_k=state.max_k, scale=float(scale), out=out,
        )
        return cp_local(out, local_rows, state) if state.cp_prefill else out

    return core


class GDNStateLayer(nn.Module):
    """One GDN layer's selected CPR pool, keyed by SGLang request-pool rows.

    Pool tensors are non-persistent buffers, so SGLang's memory accounting and release/resume see
    them. A fresh prefill takes a request's row from zero; boundary resync runs inside the decode
    kernel, so no host driver is needed for eager steps.
    """

    def __init__(self, module: GDN, *, capacity: int, slot_space: int, step: Callable[[], StepState]) -> None:
        super().__init__()
        from isoexec.ops import gdn

        gdn.refuse_incompatible_flags()
        self._step = step
        self.capacity = capacity
        self._pool = gdn.build_state_pool(
            max_num_seqs=capacity, slot_map_hint=slot_space, chunk_size=int(gdn.fla_chunk_size()),
            on_alloc=self._register_pool_tensor,
            conv_weight=module.conv_w.squeeze(1), conv_bias=None, A_log=module.A_log, dt_bias=module.dt_bias,
            num_k_heads=module.key_heads_local, head_k_dim=module.key_head_dim,
            num_v_heads=module.value_heads_local, head_v_dim=module.value_head_dim,
            activation="silu", dtype=module.conv_w.dtype, device=module.conv_w.device,
        )

    def _register_pool_tensor(self, name: str, tensor: torch.Tensor) -> None:
        self.register_buffer("cpr_" + name.lstrip("_"), tensor, persistent=False)

    def pool_bytes(self) -> int:
        seen, total = set(), 0
        for buffer in self.buffers():
            key = buffer.untyped_storage().data_ptr()
            if key not in seen:
                seen.add(key)
                total += buffer.untyped_storage().nbytes()
        return total

    @torch.no_grad()
    def forward(self, q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, *, conv_weight, cu_seqlens_cpu=None):
        """Run the pool over this step's requests with the module's current weights."""
        del cu_seqlens, cu_seqlens_cpu  # The step state carries request boundaries.
        from isoexec.ops.gdn import defer_ab

        state = self._step()
        pool = self._pool
        pool.conv_weight = conv_weight.squeeze(1)
        pool.A_log, pool.dt_bias = A_log, dt_bias
        mixed = torch.cat((q.flatten(1), k.flatten(1), v.flatten(1)), dim=-1)
        local_rows = mixed.shape[0]
        if state.cp_prefill:
            # The recurrence and its convolution read whole sequences: every CP rank scans the global
            # stream and keeps the full state, so later (unsplit) decode continues from it.
            mixed, alpha, beta = cp_global(mixed, state), cp_global(alpha, state), cp_global(beta, state)
        if not defer_ab(pool):
            alpha, beta = alpha.contiguous(), beta.contiguous()
        if state.mode == "decode":
            return pool.decode(state.req_pool_indices, mixed, alpha, beta)
        qsl = state.cu_q_list
        out = pool.prefill(state.req_pool_indices, list(state.req_pool_indices_cpu), mixed, alpha, beta, qsl,
                           has_initial_state=[False] * state.batch_size, conv_metadata=None,
                           prefill_query_start_loc=state.cu_q)
        return cp_local(out, local_rows, state) if state.cp_prefill else out


def bind_gdn_cores(body: fx.GraphModule, *, capacity: int, slot_space: int,
                   step: Callable[[], StepState]) -> list[GDNStateLayer]:
    """Bind every GDN core and its convolution to a request-pool-keyed CPR pool."""
    table = OpTable()
    layers = []
    for site, module in executed_modules(body, prefix="body"):
        if not isinstance(module, GDN):
            continue
        layer = GDNStateLayer(module, capacity=capacity, slot_space=slot_space, step=step)
        module.add_module("core", layer)
        module.attach_core(gdn_core_resolution(site, partial(layer, conv_weight=module.conv_w),
                                               table=table, provider=PROVIDER))
        layers.append(layer)
    return layers
