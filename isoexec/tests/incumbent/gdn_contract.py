"""Keep the incumbent model's chunk argument at the test-oracle boundary."""

from functools import wraps


def legacy_core(fn, *, check_reference_chunk=False):
    """Adapt the old nine-argument oracle ABI to the tensor-only operation.

    Native reference composition historically checked explicit chunk pins; selected
    providers own their pins. The semantic reference never used the chunk argument.
    """
    @wraps(fn)
    def core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size=None, *, cu_seqlens_cpu=None):
        if check_reference_chunk and chunk_size is not None:
            from isoexec.ops._dispatch import backend_module, selected

            if selected("gdn") is None:
                pinned = backend_module("gdn", "gdn_ops", reference=True).fla_chunk_size()
                if int(pinned) != int(chunk_size):
                    raise ValueError(f"GDN.chunk_size {chunk_size} != the kernel's pinned chunk {pinned}")
        metadata = {} if cu_seqlens_cpu is None else {"cu_seqlens_cpu": cu_seqlens_cpu}
        return fn(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, **metadata)

    return core
