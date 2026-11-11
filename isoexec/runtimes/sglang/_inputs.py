"""Read one SGLang ForwardBatch into the step state the bound cores and the graph consume."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import torch

from isoexec.runtimes.engine_ops import BindingError
from isoexec.schema import SequenceContext, make_sequence_context

#: Forward modes the native model serves: no chunked/mixed prefill, speculative decoding or DP idle steps.
SERVED_MODES = ("EXTEND", "DECODE")


@dataclass(frozen=True)
class DcpPlan:
    """How one decode-CP rank rebuilds this step's KV in global token order.

    SGLang stores token ``t`` of a request at widened slot ``s = req_to_token[row, t]`` on rank
    ``s % dcp`` and physical row ``s // dcp``. ``dest`` indexes the step's dense KV buffer (requests at
    ``page``-aligned offsets); ``owned`` selects the slots this rank stores; ``owner`` names each
    destination's rank. ``block_table`` pages the dense buffer, so the bound kernel sees the same
    keys in the same order as a single rank holding all of them.
    """

    size: int
    rank: int
    group: Any
    rows: torch.Tensor
    dest_owned: torch.Tensor
    owner: torch.Tensor
    total: int
    block_table: torch.Tensor
    write_mask: torch.Tensor


@dataclass(frozen=True)
class StepState:
    """Host facts and device geometry of one forward, built once before the graph runs.

    ``req_pool_indices`` are SGLang request-pool rows; they name GDN state slots. ``block_table`` maps
    each request's KV pages, read from ``req_to_token`` at page granularity.
    """

    mode: str
    batch_size: int
    query_lens: tuple[int, ...]
    seq_lens_cpu: tuple[int, ...]
    req_pool_indices: torch.Tensor
    req_pool_indices_cpu: tuple[int, ...]
    cu_q: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    max_q: int
    max_k: int
    kv_pool: Any
    write_loc: Any
    forward_batch: Any
    dcp: DcpPlan | None = None
    #: Prefill CP: the graph runs this rank's zigzag rows; sequence-mixing cores gather the global stream.
    cp_prefill: bool = False

    @property
    def tokens(self) -> int:
        """Tokens that belong to requests; attention-DP padding past them is not run."""
        return sum(self.query_lens)

    @property
    def cu_q_list(self) -> list[int]:
        out = [0]
        for length in self.query_lens:
            out.append(out[-1] + length)
        return out


def _first_tokens(write_loc, count: int):
    """``write_loc`` restricted to the first ``count`` tokens."""
    return dataclasses.replace(write_loc, **{
        name: getattr(write_loc, name)[:count] for name in ("loc", "swa_loc", "full_loc")
        if getattr(write_loc, name) is not None})


def _ints(value, count: int, field: str) -> tuple[int, ...]:
    if value is None:
        raise BindingError(f"ForwardBatch.{field} is missing")
    if isinstance(value, torch.Tensor):
        value = value.tolist()
    out = tuple(int(item) for item in value)
    if len(out) != count:
        raise BindingError(f"ForwardBatch.{field} has {len(out)} entries for {count} requests")
    return out


def _dcp_plan(forward_batch, rows: torch.Tensor, seq_lens_cpu: tuple[int, ...], req_to_token, page_size: int,
              device) -> tuple[DcpPlan, Any]:
    from sglang.srt.distributed.parallel_state import get_dcp_group
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc

    group = get_dcp_group()
    size, rank = group.world_size, group.rank_in_group
    starts, offset = [], 0
    for length in seq_lens_cpu:
        starts.append(offset)
        offset += -(-length // page_size) * page_size
    slots = torch.cat([req_to_token[row, :length] for row, length in zip(rows.tolist(), seq_lens_cpu)]).long()
    dest = torch.cat([torch.arange(start, start + length, device=device)
                      for start, length in zip(starts, seq_lens_cpu)])
    owner = torch.remainder(slots, size)
    owned = owner == rank
    pages = max((-(-length // page_size) for length in seq_lens_cpu), default=0)
    table = torch.stack([torch.arange(start // page_size, start // page_size + pages, device=device)
                         for start in starts]).to(torch.int32)
    owner_dense = torch.full((max(offset, 1),), -1, dtype=torch.long, device=device)
    owner_dense[dest] = owner
    # Writes follow SGLang's own decode-CP backends: the owner keeps the token, at row slot // dcp.
    mask = torch.remainder(forward_batch.positions, size) == rank
    loc = KVWriteLoc(forward_batch.out_cache_loc // size, physical=forward_batch.out_cache_loc_is_physical)
    plan = DcpPlan(size=size, rank=rank, group=group, rows=torch.div(slots[owned], size, rounding_mode="floor"),
                   dest_owned=dest[owned], owner=owner_dense, total=max(offset, 1), block_table=table.contiguous(),
                   write_mask=mask)
    return plan, loc


def step_state(forward_batch, *, page_size: int, cp_prefill: bool = False) -> StepState:
    """Validate the batch and build its step state; refuses modes and cached prefixes this host does not serve.

    Decode builds only device ops on SGLang's persistent batch buffers and host values fixed for the
    engine's life (batch size, the request table's width), so the same code runs eagerly and inside a
    captured decode graph: the page table spans the whole request table and ``max_k`` is that width,
    while ``seqused_k`` (the live ``seq_lens``) bounds what the single-split kernel reads.
    """
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import get_parallel

    mode = getattr(forward_batch.forward_mode, "name", str(forward_batch.forward_mode))
    if mode not in SERVED_MODES:
        raise BindingError(f"forward mode {mode} is not served by SglangModel (served: {SERVED_MODES})")
    count = int(forward_batch.batch_size)
    device = forward_batch.positions.device
    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    dcp_size = get_parallel().attn_dcp_size
    backend = get_attn_backend()
    req_to_token = backend.req_to_token_pool.req_to_token
    rows = forward_batch.req_pool_indices.to(torch.long)
    write_loc = KVWriteLoc.for_batch(forward_batch)
    if mode == "DECODE" and dcp_size == 1:
        width = int(req_to_token.shape[1])
        pages = (width + page_size - 1) // page_size
        table = req_to_token[rows, : pages * page_size]
        table = (table if page_size == 1 else table[:, ::page_size] // page_size).to(torch.int32)
        host_rows = () if capturing else _ints(
            forward_batch.req_pool_indices_cpu if getattr(forward_batch, "req_pool_indices_cpu", None) is not None
            else forward_batch.req_pool_indices, count, "req_pool_indices")
        return StepState(
            mode="decode", batch_size=count, query_lens=(1,) * count, seq_lens_cpu=(),
            req_pool_indices=rows, req_pool_indices_cpu=host_rows,
            cu_q=torch.arange(count + 1, dtype=torch.int32, device=device),
            seq_lens=forward_batch.seq_lens.to(torch.int32), block_table=table.contiguous(),
            max_q=1, max_k=pages * page_size, kv_pool=backend.token_to_kv_pool, write_loc=write_loc,
            forward_batch=forward_batch, cp_prefill=cp_prefill,
        )
    if capturing:
        raise BindingError(f"{mode} under decode CP or prefill is not captured; it must run eagerly")
    tokens = int(forward_batch.input_ids.shape[0]) if forward_batch.input_ids is not None \
        else int(forward_batch.positions.shape[-1])
    seq_lens_cpu = _ints(forward_batch.seq_lens_cpu, count, "seq_lens_cpu")
    if mode == "EXTEND":
        query_lens = _ints(forward_batch.extend_seq_lens_cpu, count, "extend_seq_lens_cpu")
        prefixes = _ints(forward_batch.extend_prefix_lens_cpu, count, "extend_prefix_lens_cpu")
        if any(prefixes):
            # GDN state cannot resume a prefix it did not scan; radix cache and chunked prefill stay off.
            raise BindingError(f"an extend step carries cached prefixes {prefixes}; SglangModel prefills from zero")
        if any(q != s for q, s in zip(query_lens, seq_lens_cpu)):
            raise BindingError(f"extend lengths {query_lens} disagree with sequence lengths {seq_lens_cpu}")
    else:
        query_lens = (1,) * count
    if sum(query_lens) != tokens:
        # Attention-DP MLP sync pads extend inputs past the requests' tokens (to the attention-TP multiple
        # or the DP maximum). The trailing rows belong to no request: they are neither run nor written.
        padded = (mode == "EXTEND" and sum(query_lens) < tokens and dcp_size == 1 and not cp_prefill
                  and getattr(forward_batch, "global_num_tokens_cpu", None) is not None)
        if not padded:
            raise BindingError(f"query lengths {query_lens} do not cover the {tokens} batch tokens")
        write_loc = _first_tokens(write_loc, sum(query_lens))
    max_k = max(seq_lens_cpu) if seq_lens_cpu else 0
    pages = (max_k + page_size - 1) // page_size
    table = req_to_token[rows, : pages * page_size]
    table = (table if page_size == 1 else table[:, ::page_size] // page_size).to(torch.int32).contiguous()
    cu = [0]
    for length in query_lens:
        cu.append(cu[-1] + length)
    dcp = None
    if dcp_size > 1:
        dcp, write_loc = _dcp_plan(forward_batch, rows, seq_lens_cpu, req_to_token, page_size, device)
        table = dcp.block_table
    return StepState(
        mode=mode.lower(),
        batch_size=count,
        query_lens=query_lens,
        seq_lens_cpu=seq_lens_cpu,
        req_pool_indices=rows,
        req_pool_indices_cpu=_ints(forward_batch.req_pool_indices_cpu
                                   if getattr(forward_batch, "req_pool_indices_cpu", None) is not None
                                   else forward_batch.req_pool_indices, count, "req_pool_indices"),
        cu_q=torch.tensor(cu, dtype=torch.int32, device=device),
        seq_lens=forward_batch.seq_lens.to(torch.int32).contiguous(),
        block_table=table,
        max_q=max(query_lens) if query_lens else 0,
        max_k=max_k,
        kv_pool=backend.token_to_kv_pool,
        write_loc=write_loc,
        forward_batch=forward_batch,
        dcp=dcp,
        cp_prefill=cp_prefill,
    )


def sequence_context(step: StepState, input_ids: torch.Tensor | None, positions: torch.Tensor,
                     *, mrope: bool) -> SequenceContext:
    """Graph sequence context from SGLang positions and the step's request boundaries.

    Under prefill CP the graph holds this rank's zigzag rows: positions are theirs, and the bound
    cores take request boundaries from the step state, so the context carries one local segment.
    """
    if positions.dtype not in (torch.int32, torch.int64) or positions.ndim != 1:
        raise BindingError("SglangModel positions must be one-dimensional integer positions")
    pos = positions.to(torch.int64)
    if mrope:
        pos = pos.expand(3, -1)
    ids = None if input_ids is None else input_ids.to(torch.int64)
    if step.cp_prefill:
        count = int(pos.shape[-1])
        cu = torch.tensor([0, count], dtype=torch.int32, device=pos.device)
        # The captured graph guards every scalar's Python type: max_kv stays a host int here too, an upper
        # bound over the step's global KV lengths.
        return make_sequence_context(pos.contiguous(), cu, max_q=max(count, 1), max_kv=max(step.max_k, count, 1),
                                     input_ids=ids)
    return make_sequence_context(pos.contiguous(), step.cu_q, max_q=step.max_q, max_kv=max(step.max_k, step.max_q),
                                 input_ids=ids)
