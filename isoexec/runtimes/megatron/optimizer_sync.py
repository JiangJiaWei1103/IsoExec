"""Finish pinned optimizer copies before serving or offloading a new policy."""
import torch


def finish_optimizer_step(optimizer, modules):
    """Drain CPU-master copy-back before model offload or logical weight extraction."""
    from megatron.core.optimizer import ChainedOptimizer
    from isoexec.ops.moe_sm90.param_storage import bump_sync_epoch

    # Only the pinned CPU-offload optimizer needs the copy-back repair. Native
    # GPU optimizers already copy masters and dispatch their parameter gather.
    optimizers = (
        optimizer.chained_optimizers if isinstance(optimizer, ChainedOptimizer) else [optimizer]
    )
    repaired = False
    for opt in optimizers:
        inner = opt.optimizer
        if not hasattr(inner, "cpu_copys_map_gpu_param") or not inner.cpu_copys_map_gpu_param:
            continue
        torch.cuda.synchronize()
        copies = inner.cpu_copys_map_gpu_param
        torch._foreach_copy_([p.data for p in copies.values()], [p.data for p in copies])
        pairs = [(p, fp32) for p, fp32 in inner.param_to_fp32_param.items() if p not in inner.gpu_params_map_cpu_copy]
        if pairs:
            torch._foreach_copy_([p.data for p, _ in pairs], [p.data for _, p in pairs])
        torch.cuda.synchronize()
        opt._copy_main_params_to_model_params()
        repaired = True
    if repaired:
        for chunk in modules:
            chunk.start_param_sync(force_sync=True)
        torch.cuda.synchronize()
    bump_sync_epoch()
