"""vLLM shared-latent MLA cache transport, recovered from SkyRL-ZeroKL.

Origin: 628b322d3ab88a0f9e833e322907d4af3f3a7d67,
ops/attention/mla_absorbed_backend.py. Arithmetic is delegated to owned MLA
operators and released FA3. Decode graphs require eager cache initialization;
the KV wake seam zeros discarded latent pages before a captured graph can read them.
"""
import torch

from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl, FlashAttentionMetadataBuilder
from vllm.v1.attention.backend import MultipleOf, AttentionCGSupport

from isoexec.ops.attention.mla_absorbed import absorb_query, absorbed_kernel, unabsorb_output
from isoexec.ops.attention.mla_fa3 import flash_attn_paged


class MLAMetadataBuilder(FlashAttentionMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.aot_schedule = False


class MLABackend(FlashAttentionBackend):
    forward_includes_kv_cache_update = True

    @staticmethod
    def get_name():
        return 'CUSTOM'

    @staticmethod
    def get_impl_cls():
        return MLAImpl

    @staticmethod
    def get_builder_cls():
        return MLAMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str='auto'):
        if num_kv_heads != 1:
            raise ValueError('absorbed MLA stores one shared latent per token')
        return num_blocks, block_size, head_size

    @staticmethod
    def get_kv_cache_stride_order(include_num_layers_dimension=False):
        return (0, 1, 2, 3) if include_num_layers_dimension else (0, 1, 2)

    @classmethod
    def get_supported_head_sizes(cls):
        return [320, 576]

    @staticmethod
    def get_supported_kernel_block_sizes():
        return [MultipleOf(16)]

    @classmethod
    def is_mla(cls):
        return True

    @classmethod
    def supports_batch_invariance(cls):
        return True


class MLAImpl(FlashAttentionImpl):
    def __init__(self, *args, kv_lora_rank, qk_rope_head_dim, **kwargs):
        super().__init__(*args, **kwargs)
        self.kv_lora_rank = kv_lora_rank
        # The inherited dense probe sees width576 and may choose FA2. Our kernel
        # receives rotary width64 plus qv width512, the qualified FA3 MLA API.
        self.vllm_flash_attn_version = 3
        if kv_lora_rank + qk_rope_head_dim != self.head_size or self.num_kv_heads != 1:
            raise ValueError('inconsistent absorbed MLA cache geometry')
        self._initialized_cache = None
        self._cache = None

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output=None, output_scale=None, output_block_scale=None):
        from vllm.model_executor.layers.attention.attention import get_attention_context
        from vllm import _custom_ops
        if output is None or output_scale is not None or output_block_scale is not None:
            raise ValueError('MLA requires an unquantized output buffer')
        metadata, _, cache, slots = get_attention_context(layer.layer_name)
        if metadata is None:
            return output.zero_()
        if not metadata.causal or metadata.use_cascade or self.dcp_world_size != 1:
            raise ValueError('MLA requires causal, non-cascade, DCP1 execution')
        if self.kv_cache_dtype not in ('auto', 'bfloat16'):
            raise ValueError('MLA cache is bf16 only')
        pointer = cache.data_ptr()
        if self._initialized_cache != pointer:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('MLA cache must be initialized by eager warmup before graph capture')
            # FA3 can evaluate zero * padded V. Unwritten padding must be finite.
            cache.zero_()
            self._initialized_cache = pointer
            self._cache = cache
        n = metadata.num_actual_tokens
        latent = key[:n].reshape(-1, self.head_size)
        _custom_ops.concat_and_cache_mla(latent[:, :self.kv_lora_rank], latent[:, self.kv_lora_rank:],
            cache, slots[:n].flatten(), kv_cache_dtype=self.kv_cache_dtype, scale=layer._k_scale)
        q_latent, q_pe = query[:n].split((self.kv_lora_rank, self.head_size - self.kv_lora_rank), dim=-1)
        result = absorbed_kernel(q_latent, q_pe, cache, metadata.block_table, metadata.query_start_loc,
            metadata.seq_lens, max(metadata.max_query_len, 1), metadata.max_seq_len,
            scale=self.scale, kv_lora_rank=self.kv_lora_rank, flash_attn=flash_attn_paged)
        output[:n].copy_(result)
        output[n:].zero_()
        return output


def reset_latent_caches(model):
    """Reset only this worker's latent caches after their pages are remapped."""
    reset = 0
    for layer in model.modules():
        impl = getattr(layer, 'impl', None)
        if isinstance(impl, MLAImpl) and impl._cache is not None:
            impl._cache.zero_()
            impl._initialized_cache = impl._cache.data_ptr()
            reset += 1
    return reset


def install_kv_wake_reset():
    """Use vLLM's KV-only seam; weights-only wake must not touch unmapped KV."""
    from functools import wraps
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker
    original = GPUModelRunner.post_kv_cache_wake_up
    if getattr(original, '_isoexec_mla', False):
        return

    @wraps(original)
    def post_kv_cache_wake_up(runner):
        result = original(runner)
        reset_latent_caches(runner.model)
        return result

    post_kv_cache_wake_up._isoexec_mla = True
    GPUModelRunner.post_kv_cache_wake_up = post_kv_cache_wake_up
    original_sleep = Worker.sleep
    if not getattr(original_sleep, '_isoexec_mla', False):
        @wraps(original_sleep)
        def sleep(worker, level=1):
            if level != 1 and any(isinstance(getattr(layer, 'impl', None), MLAImpl)
                                  for layer in worker.model_runner.model.modules()):
                raise RuntimeError('absorbed MLA currently qualifies only level-1 sleep')
            return original_sleep(worker, level)

        sleep._isoexec_mla = True
        Worker.sleep = sleep


def make_attention(*, num_heads, kv_lora_rank, qk_rope_head_dim, scale, cache_config, prefix):
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    head_size = kv_lora_rank + qk_rope_head_dim

    class LatentPagedAttention(Attention):
        def get_kv_cache_spec(self, vllm_config):
            return MLAAttentionSpec(block_size=vllm_config.cache_config.block_size,
                num_kv_heads=1, head_size=head_size, dtype=torch.bfloat16,
                cache_dtype_str=vllm_config.cache_config.cache_dtype)

    return LatentPagedAttention(num_heads=num_heads, head_size=head_size, head_size_v=kv_lora_rank,
        scale=scale, num_kv_heads=1, cache_config=cache_config, quant_config=None, prefix=prefix,
        attn_backend=MLABackend, kv_lora_rank=kv_lora_rank, qk_rope_head_dim=qk_rope_head_dim)


def stage(attention):
    def core(q_nope, q_pe, c, k_pe, uk, uv, seq, scale):
        q = torch.cat((absorb_query(q_nope, uk), q_pe), dim=-1)
        latent = torch.cat((c, k_pe), dim=-1).unsqueeze(1)
        out = attention(q, latent, c.unsqueeze(1), output_shape=(q.shape[0], q.shape[1], c.shape[-1]))
        return unabsorb_output(out.view(q.shape[0], q.shape[1], c.shape[-1]), uv)
    return core
