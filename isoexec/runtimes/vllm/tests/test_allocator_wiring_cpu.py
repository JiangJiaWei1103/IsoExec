"""The real vLLM wrapper constructor must bind the plugin's sleepable allocator."""


def test_wrapper_binds_plugin_allocator_through_moe_storage_seam(monkeypatch):
    from isoexec.ops import moe
    from isoexec.runtimes.vllm import vllm_plugin, wrapper

    installed = []
    monkeypatch.setattr(moe, "set_buffer_allocator", installed.append)
    wrapper._install_sleepable_moe_allocator()
    assert installed == [vllm_plugin.alloc_sleepable]
