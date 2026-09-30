"""Realize projected GDN state with SGLang's recurrent-pool layer."""

from __future__ import annotations

import torch

from isoexec.runtimes.engine_ops import BindingError
from isoexec.runtimes.engine_surface import GdnLive
from isoexec.runtimes.projection import ProjectedGDNState
from isoexec.runtimes.sglang.bindings import SGLangGDNStateLayer


def realize_gdn_state(
    *,
    prefix: str,
    live: GdnLive,
    projection: ProjectedGDNState,
    capacity: int,
    lazy_resync: bool,
) -> SGLangGDNStateLayer:
    """Validate selected-implementation requirements and allocate one SGLang GDN state layer."""
    from isoexec.ops.gdn import fla_chunk_size
    from isoexec.schema import torch_dtype

    local = projection.local
    live_geometry = {
        "num_key_heads": live.key_heads,
        "num_value_heads": live.value_heads,
        "key_head_dim": live.key_head_dim,
        "value_head_dim": live.value_head_dim,
    }
    for field, value in live_geometry.items():
        if local[field] != value:
            raise BindingError(f"{prefix}: projected {field} {local[field]} != placed module {value}")
    conv_weight = live.conv_weight()
    if conv_weight.dtype != torch_dtype(projection.conv_dtype):
        raise BindingError(
            f"{prefix}: projected convolution state dtype {projection.conv_dtype!r} "
            f"!= live convolution dtype {conv_weight.dtype}"
        )
    if torch_dtype(projection.ssm_dtype) != torch.float32:
        raise BindingError(f"{prefix}: selected gdn.core requires fp32 recurrent state, got {projection.ssm_dtype!r}")
    return SGLangGDNStateLayer(
        prefix=prefix,
        live=live,
        projection=projection,
        chunk_size=int(fla_chunk_size()),
        capacity=capacity,
        lazy_resync=lazy_resync,
    )


__all__ = ["realize_gdn_state"]
