"""Shared-latent MLA over SGLang's native token pool and persistent decode metadata."""
import torch
from ...ops.attention.resolve import CORE_MLA_FA3_IMPL
from ..engine_ops import BindingError
from .bindings import TorchVarlenOverSGLangKV


class LatentSGLangBinding(TorchVarlenOverSGLangKV):
    """Reuse host metadata translation while retaining one latent cache row/token.

    THE ID IS NOT A LABEL ON THIS CLASS, it is the name of the arithmetic ``run_mla`` below
    performs, and ``run_mla`` performs ONE recipe: ``absorbed_kernel`` over ``flash_attn_paged``,
    which is ``fa3_absorbed_ns1`` and nothing else. So the id is imported from the family rather
    than written here as a literal. A literal could be edited to say ``sm90_absorbed_segtree`` --
    to make a digest comparison against a trainer that selected the SEG-tree kernel agree -- while
    this method went on running FA3. That is agreement on paper and divergence in fact, which is
    the one failure this op cannot survive. Serving the SEG-tree recipe on this host means writing
    a binding that calls it, not renaming this one.
    """
    impl_id = CORE_MLA_FA3_IMPL
    #: Report material only: the impl declares no inputs, so none of this enters the digest.
    pins = {"kv_layout": "sglang_latent_pool"}

    def __init__(self):
        super().__init__()
        self._initialized_latent = {}

    def reset_latent_cache(self):
        """Restore finite padding after the native KV allocation is remapped."""
        cleared_bytes = 0
        for layer_id in self._initialized_latent:
            buffer = self._pool.get_key_buffer(layer_id)
            buffer.zero_()
            cleared_bytes += buffer.numel() * buffer.element_size()
            self._initialized_latent[layer_id] = buffer.data_ptr()
        print('[ISOEXEC-SGLANG-SLEEP] latent KV padding reset: '
              f'{len(self._initialized_latent)} layers, {cleared_bytes} bytes', flush=True)

    def run_mla(self, q_nope, q_pe, c, k_pe, uk, uv, seq, scale, *, layer_ref):
        from ...ops.attention.mla_absorbed import absorb_query, absorbed_kernel, unabsorb_output
        from ...ops.attention.mla_fa3 import flash_attn_paged
        st, table, cu_q, lengths, maximum = self._geometry(q_nope.device)
        if self._page_size % 16:
            raise BindingError('SGLang absorbed MLA requires a page size divisible by 16')
        if c.dtype != torch.bfloat16 or getattr(self._pool, 'dtype', None) != torch.bfloat16:
            raise BindingError('SGLang absorbed MLA requires a bf16 latent cache')
        attn = self.layer(layer_ref)
        buffer = self._pool.get_key_buffer(attn.layer_id)
        if buffer.shape[-1] != c.shape[-1] + k_pe.shape[-1]:
            raise BindingError('SGLang latent KV pool width does not match the declared MLA geometry')
        pointer = buffer.data_ptr()
        if self._initialized_latent.get(attn.layer_id) != pointer:
            if torch.cuda.is_current_stream_capturing():
                raise BindingError('SGLang latent KV padding must be initialized before capture')
            # Masked FA3 V padding must be finite (zero * NaN is NaN).
            buffer.zero_()
            self._initialized_latent[attn.layer_id] = pointer
        self._pool.set_mla_kv_buffer(attn, st.out_cache_loc, c.unsqueeze(1), k_pe.unsqueeze(1))
        cache = buffer.view(-1, self._page_size, buffer.shape[-1])
        query = absorb_query(q_nope, uk)
        latent = absorbed_kernel(query, q_pe, cache, table, cu_q, lengths,
                                 int(st.max_query_len), int(maximum), scale=scale,
                                 kv_lora_rank=c.shape[-1], flash_attn=flash_attn_paged)
        self.calls += 1
        return unabsorb_output(latent, uv)


def core_for(binding, layer_ref):
    def core(q_nope, q_pe, c, k_pe, uk, uv, seq, scale):
        return binding.run_mla(q_nope, q_pe, c, k_pe, uk, uv, seq, scale, layer_ref=layer_ref)
    return core
