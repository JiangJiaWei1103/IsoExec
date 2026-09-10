"""Packed sample indexing using the model-owned logprob operation."""

from typing import Optional
import torch


def _find_isoexec_stage(actor_module):
    from isoexec.runtimes.megatron.host import IsoExecModel

    chunks = actor_module if isinstance(actor_module, (list, tuple)) else [actor_module]
    for chunk in chunks:
        inner = chunk
        for _ in range(4):
            if isinstance(inner, IsoExecModel):
                return inner
            if hasattr(inner, "module"):
                inner = inner.module
            else:
                break
    return None


def _isoexec_logprobs_packed_sequences(
    stage,
    vocab_parallel_logits: torch.Tensor,
    target: torch.Tensor,
    cu_seqlens_padded: torch.Tensor,
    unpacked_seqlen: int,
    *,
    cp_group=None,
    chunk_size: Optional[int] = None,
    attention_mask: Optional[torch.Tensor] = None,
    sub_seq_lengths: Optional[list[list[int]]] = None,
) -> torch.Tensor:
    from skyrl.backends.skyrl_train.distributed.megatron.model_utils import (
        _packed_sequence_indices,
        _packed_subseq_row_indices_offsets_and_lens,
    )

    cp_size = 1 if cp_group is None else torch.distributed.get_world_size(cp_group)
    if cp_size > 1:
        raise NotImplementedError(
            f"enable_isoexec=true with context_parallel_size={cp_size}: the unified host builds ONE SequenceContext per microbatch from cu_seqlens (un-split), so a CP-sharded logprob has no counterpart here. The worker refuses CP>1 before the build; this is the second gate."
        )
    vocab_parallel_logits = vocab_parallel_logits.squeeze(0)
    target = target.squeeze(0)
    batch_size = len(sub_seq_lengths) if sub_seq_lengths is not None else cu_seqlens_padded.shape[0] - 1
    if attention_mask is not None:
        attention_mask = attention_mask.to(device=target.device, dtype=torch.bool)
    cu_seqlens_padded, _, seq_indices, seq_offsets, seq_lens_padded = _packed_sequence_indices(
        cu_seqlens_padded, target.shape[0], target.device
    )
    next_offsets = torch.remainder(seq_offsets + 1, seq_lens_padded[seq_indices])
    rolled_targets = target[cu_seqlens_padded[seq_indices] + next_offsets]
    seq_len_local = int(vocab_parallel_logits.shape[0])
    use_chunked = chunk_size is not None and int(chunk_size) < seq_len_local
    step = seq_len_local if not use_chunked else int(chunk_size)
    parts = []
    for lg, tg in zip(torch.split(vocab_parallel_logits, step, dim=0), torch.split(rolled_targets, step, dim=0)):
        parts.append(stage.compute_logprobs(lg.float().contiguous(), tg, 1.0))
    probs = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    if probs.dim() != 1:
        raise ValueError(f"expected 1D per-token logprobs from the unified chain, got shape {tuple(probs.shape)}")
    out_logprobs = torch.zeros((batch_size, unpacked_seqlen - 1), dtype=probs.dtype, device=probs.device)
    _, _, seq_indices, seq_offsets, seq_lens_padded = _packed_sequence_indices(
        cu_seqlens_padded, probs.shape[0], probs.device
    )
    if sub_seq_lengths is not None:
        row_indices, row_offsets, seq_lens = _packed_subseq_row_indices_offsets_and_lens(
            cu_seqlens_padded, sub_seq_lengths, probs.device
        )
        valid_counts = torch.clamp(seq_lens - 1, min=0)
        packed_mask = seq_offsets < valid_counts[seq_indices]
        output_cols = row_offsets[seq_indices[packed_mask]] + seq_offsets[packed_mask]
        output_rows = row_indices[seq_indices[packed_mask]]
        output_in_bounds = output_cols < unpacked_seqlen - 1
        out_logprobs[output_rows[output_in_bounds], output_cols[output_in_bounds]] = probs[packed_mask][
            output_in_bounds
        ]
        return out_logprobs
    if attention_mask is not None:
        seq_lens = attention_mask.sum(dim=1, dtype=torch.long)
        token_ordinals = attention_mask.to(torch.long).cumsum(dim=1)
        output_mask = attention_mask[:, :-1] & (token_ordinals[:, :-1] < seq_lens.unsqueeze(1))
        valid_counts = torch.clamp(seq_lens - 1, min=0)
        packed_mask = seq_offsets < valid_counts[seq_indices]
        out_logprobs[output_mask] = probs[packed_mask]
        return out_logprobs
    valid_counts = torch.clamp(seq_lens_padded - 1, min=0)
    packed_mask = (seq_offsets < valid_counts[seq_indices]) & (seq_offsets < unpacked_seqlen - 1)
    out_logprobs[seq_indices[packed_mask], seq_offsets[packed_mask]] = probs[packed_mask]
    return out_logprobs


def bind(wrapper, model_config):
    """Preserve SkyRL's accumulation schedule and IsoExec's replicated-gradient finalizer."""
    from functools import partial

    stage = _find_isoexec_stage(wrapper.actor_module)
    if stage is None:
        raise RuntimeError("trainer.enable_isoexec=true but no IsoExec Megatron stage was built")
    if not wrapper.remove_microbatch_padding:
        raise ValueError("trainer.enable_isoexec requires trainer.remove_microbatch_padding=true")
    wrapper._packed_logprobs = partial(packed_logprobs, stage)
    wrapper._forward_kwargs = {"fp32_output": False}
    wrapper._finalize_grads = model_config.finalize_model_grads_func


def packed_logprobs(
    stage,
    logits,
    target,
    cu_seqlens,
    unpacked_seqlen,
    *,
    vocab_start_index,
    vocab_end_index,
    group,
    inference_only,
    cp_group=None,
    chunk_size=None,
    attention_mask=None,
    sub_seq_lengths=None,
):
    return _isoexec_logprobs_packed_sequences(
        stage,
        logits,
        target,
        cu_seqlens,
        unpacked_seqlen,
        cp_group=cp_group,
        chunk_size=chunk_size,
        attention_mask=attention_mask,
        sub_seq_lengths=sub_seq_lengths,
    )


def scale_logits(logits, temperature):
    """Use the engine's fp32 tensor divide, including non-unit temperatures."""
    from isoexec.common import temperature_divide

    return temperature_divide(logits.float(), temperature)
