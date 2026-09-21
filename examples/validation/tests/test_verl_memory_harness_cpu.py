"""The stress harness must use native response counts and worker lifetime."""

import importlib.util
import inspect
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

path = Path(__file__).resolve().parents[1] / "verl_megatron_memory_gpu.py"
spec = importlib.util.spec_from_file_location("verl_memory_harness", path)
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


def config():
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {
                    "ppo_mini_batch_size": 32,
                    "ppo_micro_batch_size_per_gpu": 1,
                    "ppo_epochs": 1,
                    "megatron": {
                        "tensor_model_parallel_size": 4,
                        "pipeline_model_parallel_size": 1,
                        "context_parallel_size": 1,
                    },
                },
                "rollout": {"n": 16},
            },
            "data": {"train_batch_size": 128},
        }
    )


def test_default_plan_matches_native_response_expansion():
    plan = harness.batch_plan(config())
    assert plan["production_global_minibatch"] == 512
    assert plan["microbatches_per_minibatch_per_rank"] == 256
    assert plan["minibatches_per_epoch"] == plan["optimizer_updates_per_step"] == 4
    assert plan["microbatches_per_step_per_rank"] == plan["test_sequences_per_rank"] == 1024
    assert plan["batch_counts_match_production"] and not plan["reduced_batch_test"]


def test_reduced_test_is_explicit_and_does_not_relabel_production():
    plan = harness.batch_plan(config(), microbatches=16, minibatches=2)
    assert plan["production_local_minibatch"] == 256
    assert plan["production_minibatches_per_step"] == 4
    assert plan["microbatches_per_step_per_rank"] == 32
    assert plan["overrides"] == {"microbatches": 16, "minibatches": 2}
    assert plan["reduced_batch_test"] and not plan["batch_counts_match_production"]


def test_ppo_epochs_multiply_updates_but_not_dataset_size():
    cfg = config()
    cfg.actor_rollout_ref.actor.ppo_epochs = 2
    plan = harness.batch_plan(cfg)
    assert plan["optimizer_updates_per_step"] == 8
    assert plan["microbatches_per_step_per_rank"] == 2048
    assert plan["test_sequences_per_rank"] == 1024


@pytest.mark.parametrize("override", [{"microbatches": 0}, {"minibatches": 0}])
def test_invalid_reduction_is_refused(override):
    with pytest.raises(RuntimeError, match="positive batch-count"):
        harness.batch_plan(config(), **override)


@pytest.mark.parametrize("lengths, reduced", [(None, False), ((32, 64), True)])
def test_sequence_limits_and_overrides_are_distinguished(tmp_path, lengths, reduced):
    cfg = config()
    cfg.data.max_prompt_length = 2048
    cfg.data.max_response_length = 8192
    config_path = tmp_path / "config.yaml"
    OmegaConf.save(cfg, config_path)
    options = ["--config", str(config_path), "--out", str(tmp_path / "out")]
    if lengths is not None:
        options += ["--prompt-tokens", str(lengths[0]), "--response-tokens", str(lengths[1])]
    args = harness.resolve_arguments(harness.parser().parse_args(options))
    plan = args.sequence_plan
    assert (plan["production_prompt_limit"], plan["production_response_limit"]) == (2048, 8192)
    assert (args.prompt_tokens, args.response_tokens) == (lengths or (2048, 8192))
    assert plan["reduced_length_test"] == reduced
    assert plan["limits_match_production"] == (not reduced)
    assert plan["overrides"] == {
        "prompt_tokens": lengths[0] if lengths else None,
        "response_tokens": lengths[1] if lengths else None,
    }


def test_worker_uses_native_outer_context_and_minibatch_iteration(monkeypatch):
    import torch
    from verl.utils import tensordict_utils as tu
    from verl.workers import engine_workers

    events = []

    class Engine:
        get_data_parallel_size = staticmethod(lambda: 2)
        get_data_parallel_rank = staticmethod(lambda: 0)
        get_data_parallel_group = staticmethod(lambda: None)
        is_mp_src_rank_with_outputs = staticmethod(lambda: True)

        @contextmanager
        def train_mode(self, *, disable_auto_offload):
            events.append(("enter", disable_auto_offload))
            yield
            events.append(("exit", disable_auto_offload))

        def train_batch(self, data, loss_function):
            events.append(("update", len(data)))
            return {"loss": [-1.0], "metrics": {"grad_norm": 1.0}, "model_output": {}}

        def lr_scheduler_step(self):
            events.append(("lr", None))
            return 1e-6

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)

    def gather(output, value, group=None):
        output[:] = [value, value]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(
        engine_workers,
        "get_torch_device",
        lambda: SimpleNamespace(max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0),
    )
    actor = SimpleNamespace(
        engine=SimpleNamespace(
            forward_only=False,
            use_dynamic_bsz=False,
            max_token_len_per_gpu=64,
            micro_batch_size_per_gpu=1,
            use_fused_kernels=False,
        )
    )
    model = OmegaConf.create({"use_remove_padding": True, "use_fused_kernels": False})
    worker = harness.native_training_worker(Engine(), model, actor, 0, lambda: None, device_name="cpu")
    data = harness.batch(SimpleNamespace(dp_size=2), 2, 3, microbatches=8)
    tu.assign_non_tensor(data, mini_batch_size=4, epochs=1, seed=42, dataloader_kwargs={"shuffle": True})
    output = inspect.unwrap(engine_workers.TrainingWorker.train_mini_batch)(worker, data)
    assert events == [("enter", False)] + [
        item
        for index in range(4)
        for item in [("enter", True), ("update", 2), ("exit", True)] + ([("lr", None)] if index == 3 else [])
    ] + [("exit", False)]
    assert tu.get(output, "metrics")["grad_norm"] == [1.0] * 4
