"""Keep sleeping IsoExec static state on CPU, preserving graph buffer addresses."""
from functools import wraps


def install_latent_cache_wake_reset():
    """Reset discarded MLA padding only after native KV memory is available."""
    from sglang.srt.managers.scheduler_components import weight_updater
    from .wrapper import UnifiedModelSGLangWrapper
    from .mla import LatentSGLangBinding
    manager = weight_updater.SchedulerWeightUpdaterManager
    original = manager.resume_memory_occupation
    if getattr(original, '_isoexec_latent_cache_reset', False):
        return

    @wraps(original)
    def resume(self, recv_req):
        result = original(self, recv_req)
        tags = recv_req.tags
        if not tags or weight_updater.GPU_MEMORY_TYPE_KV_CACHE in tags:
            model = self.tp_worker.model_runner.model
            if isinstance(model, UnifiedModelSGLangWrapper):
                binding = model.attention_binding
                if isinstance(binding, LatentSGLangBinding):
                    binding.reset_latent_cache()
        return result

    resume._isoexec_latent_cache_reset = True
    manager.resume_memory_occupation = resume


def install_static_state_offload():
    from sglang.srt.managers.scheduler_components import weight_updater
    from .wrapper import UnifiedModelSGLangWrapper
    original = weight_updater._export_static_state
    if getattr(original, '_isoexec_cpu_static_state', False):
        return

    @wraps(original)
    def export(model):
        if not isinstance(model, UnifiedModelSGLangWrapper):
            return original(model)
        # Native clone() retains the full CPR request pools on GPU while the
        # weights region sleeps. Copy synchronously before that region is freed.
        # Native import writes into the original buffers after resume, retaining
        # addresses recorded by CUDA graphs and any views of these buffers.
        buffers = [(name, value.detach().to(device='cpu', copy=True))
                   for name, value in model.named_buffers()]
        print('[ISOEXEC-SGLANG-SLEEP] static buffers offloaded to CPU: '
              f'{sum(t.numel() * t.element_size() for _, t in buffers)} bytes, '
              '0 retained CUDA bytes', flush=True)
        return {'buffers': buffers}

    export._isoexec_cpu_static_state = True
    weight_updater._export_static_state = export
