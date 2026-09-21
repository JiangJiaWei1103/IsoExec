"""Paired production runs preserve native isolation and the warmup schedule."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

path = Path(__file__).resolve().parents[1] / "run_verl_qwen35_dapo.py"
spec = importlib.util.spec_from_file_location("dapo_launcher", path)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_defaults_remain_uncapped_isoexec():
    args = launcher.argument_parser().parse_args(["--out-root", "/mnt/local_store/example"])
    assert args.steps is None
    assert args.implementation == "isoexec"
    assert not args.native_sequence_parallel


def test_native_step_cap_is_explicit():
    args = launcher.argument_parser().parse_args(
        ["--out-root", "/mnt/local_store/example", "--implementation", "native", "--steps", "10"]
    )
    assert args.steps == 10
    assert args.implementation == "native"


def test_native_environment_removes_isoexec_flags_and_disables_plugins():
    env = {
        "ISOEXEC": "1",
        "ISOEXEC_FLA_SOURCE": "/source",
        "ISOEXEC_MM_X": "1",
        "PIK_CACHE": "/cache",
        "VLLM_PLUGINS": "isoexec",
        "TRITON_CACHE_DIR": "/triton",
        "PATH": "/bin",
    }
    launcher.isolate_implementation_environment(env, "native")
    assert env == {"VLLM_PLUGINS": "", "TRITON_CACHE_DIR": "/triton", "PATH": "/bin"}


def test_isoexec_environment_preserves_profile_inputs():
    env = {"ISOEXEC_FLA_SOURCE": "/source", "PIK_CACHE": "/cache"}
    launcher.isolate_implementation_environment(env, "isoexec")
    assert env == {"ISOEXEC_FLA_SOURCE": "/source", "PIK_CACHE": "/cache", "VLLM_PLUGINS": "isoexec"}


def test_native_scheduler_first_ten_steps_match_uncapped_production():
    from verl.utils.megatron.optimizer import get_megatron_optimizer_param_scheduler

    def values(total_steps, decay_steps):
        config = OmegaConf.create(
            {
                "lr_decay_steps": decay_steps,
                "lr_warmup_steps": 10,
                "lr_wsd_decay_steps": None,
                "lr_warmup_steps_ratio": 0.0,
                "total_training_steps": total_steps,
                "lr_warmup_init": 0.0,
                "lr": 1e-6,
                "min_lr": 0.0,
                "lr_decay_style": "constant",
                "weight_decay": 0.1,
                "weight_decay_incr_style": "constant",
                "use_checkpoint_opt_param_scheduler": False,
                "lr_wsd_decay_style": "exponential",
            }
        )
        optimizer = SimpleNamespace(param_groups=[{}])
        scheduler = get_megatron_optimizer_param_scheduler(optimizer, config)
        result = [(optimizer.param_groups[0]["lr"], optimizer.param_groups[0]["weight_decay"])]
        for _ in range(10):
            scheduler.step(1)
            result.append((optimizer.param_groups[0]["lr"], optimizer.param_groups[0]["weight_decay"]))
        return result

    full, capped = values(1350, None), values(10, 1350)
    assert full == capped
    assert full[0] == (0.0, 0.1)
    assert full[-1] == (1e-6, 0.1)


def test_native_sequence_parallel_requires_explicit_native_arm():
    base = ["--out-root", "/mnt/local_store/example", "--native-sequence-parallel"]
    with pytest.raises(SystemExit) as error:
        launcher.parse_arguments(base)
    assert error.value.code == 2
    _, args = launcher.parse_arguments([*base, "--implementation", "native"])
    assert args.native_sequence_parallel
