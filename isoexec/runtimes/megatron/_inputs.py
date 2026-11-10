"""Convert native packed batch fields to graph inputs."""

from itertools import pairwise

import torch

from isoexec.schema import SequenceContext, make_sequence_context


def packed_sequence_context(
    input_ids: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    *,
    max_q: int,
    max_kv: int | None,
    mrope: bool,
) -> SequenceContext:
    """Build one text-only packed context, resetting positions at each boundary.

    First-stage input_ids are [1, T]; later stages provide no token IDs.
    Supplied positions are preserved; absent
    positions start at zero for each sequence. The context belongs to this
    forward and retains host boundaries for trainer kernels.
    """
    if input_ids is not None and (input_ids.ndim != 2 or input_ids.shape[0] != 1
                                  or input_ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Megatron packed input_ids must be an integer tensor with shape [1, T]")
    if cu_seqlens.ndim != 1 or cu_seqlens.dtype != torch.int32:
        raise ValueError("Packed sequence boundaries must be a one-dimensional int32 tensor")
    ids = input_ids[0].to(dtype=torch.int64) if input_ids is not None else None
    cu_cpu = cu_seqlens.detach().to(device="cpu")
    boundaries = cu_cpu.tolist()
    if (len(boundaries) < 2 or boundaries[0] != 0 or (ids is not None and boundaries[-1] != ids.numel())
            or any(stop <= start or stop - start > max_q for start, stop in pairwise(boundaries))):
        raise ValueError("Packed boundaries must cover input_ids with positive lengths bounded by max_seqlen_q")
    device = ids.device if ids is not None else cu_seqlens.device
    count = boundaries[-1]
    cu = cu_seqlens.to(device=device)
    if position_ids is None:
        starts = torch.repeat_interleave(cu[:-1], cu[1:] - cu[:-1], output_size=count)
        positions = torch.arange(count, device=device) - starts
    else:
        if position_ids.dtype not in (torch.int32, torch.int64) or position_ids.device != device:
            raise ValueError("position_ids must be integer positions on the input_ids device")
        positions = position_ids.to(dtype=torch.int64)
        if positions.shape == (1, count):
            positions = positions[0]
        if positions.shape != (count,) and not (mrope and positions.shape == (3, count)):
            raise ValueError("position_ids must match the packed token count and the model's rotary format")
    if mrope and positions.ndim == 1:
        positions = positions.expand(3, -1)
    # Standard text capture declares contiguous position rows.
    positions = positions.contiguous()
    return make_sequence_context(positions, cu, max_q=max_q, max_kv=max_q if max_kv is None else max_kv,
                                 input_ids=ids, cu_seqlens_cpu=cu_cpu)


def cp_sequence_context(
    input_ids: torch.Tensor | None,
    cu_seqlens: torch.Tensor,
    *,
    cp: int,
    rank: int,
    max_q: int,
    max_kv: int | None,
    mrope: bool,
) -> SequenceContext:
    """One context-parallel rank's packed context: GLOBAL boundaries, local zigzag tokens.

    ``cu_seqlens`` are the global padded boundaries (each sequence a multiple of ``2 * cp``); this rank
    holds chunks ``rank`` and ``2 * cp - 1 - rank`` of every sequence, as slime's ``slice_with_cp`` and
    SkyRL's packing cut them. Positions are each local token's position inside its own sequence. The
    layout is registered for the boundary tensor so every gathered core reuses it without a host sync.
    """
    from isoexec.ops.collectives.cp_gather import build_layout, register_layout

    if cu_seqlens.ndim != 1 or cu_seqlens.dtype != torch.int32:
        raise ValueError("Packed sequence boundaries must be a one-dimensional int32 tensor")
    cu_cpu = cu_seqlens.detach().to(device="cpu")
    boundaries = cu_cpu.tolist()
    device = input_ids.device if input_ids is not None else cu_seqlens.device
    layout = build_layout(boundaries, cp, rank, device)
    if input_ids is not None and (input_ids.ndim != 2 or input_ids.shape[0] != 1
                                  or input_ids.shape[1] != layout.local):
        raise ValueError(f"CP rank {rank} must hold {layout.local} of {layout.total} packed tokens as [1, T_local]")
    cu = cu_seqlens.to(device=device)
    register_layout(cu, layout)
    positions = layout.positions.expand(3, -1) if mrope else layout.positions
    ids = input_ids[0].to(dtype=torch.int64) if input_ids is not None else None
    return make_sequence_context(positions.contiguous(), cu, max_q=max_q, max_kv=max_q if max_kv is None else max_kv,
                                 input_ids=ids, cu_seqlens_cpu=cu_cpu)
