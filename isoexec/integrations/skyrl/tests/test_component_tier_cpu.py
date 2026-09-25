"""The SkyRL launcher's MODEL TIER selection: one choice, honoured on both sides, mismatch refused.

``integrations/skyrl/tier.py`` is where a SkyRL run says which tier it builds. These are its four
obligations: the default is the incumbent ``Stack`` and moves no fleet default; a named folder
reaches BOTH the trainer's ``api.build(component_model=)`` and the engine's
``additional_config["isoexec"]["component_model"]``; a second, disagreeing declaration at the
engine's own door refuses by name; and the attestation the worker logs is read off whichever
composition the chosen tier actually holds.
"""

from types import SimpleNamespace as NS

import pytest

from isoexec.integrations.skyrl import tier
from isoexec.integrations.skyrl.config import resolve
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF

FOLDER = "isoexec.models.qwen3_5_35b_experimental"


def config():
    """A minimally-complete SkyRL config for :func:`resolve`, mirroring ``test_config_cpu``."""
    mc = NS(
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        moe_enable_routing_replay=False,
        freeze_moe_router=False,
    )
    policy = NS(
        use_torch_compile=False,
        megatron_config=mc,
        model=NS(path="tiny", lora=NS(rank=0), fake_int4_qat=NS(enabled=False)),
    )
    trainer = NS(
        enable_isoexec=True,
        algorithm=NS(temperature=1.0),
        strategy="megatron",
        bf16=True,
        remove_microbatch_padding=True,
        policy=policy,
        mtp=NS(enabled=False),
        fused_lm_head_logprob=False,
        recompute_old_logprobs_per_minibatch=True,
    )
    engine = NS(
        backend="vllm",
        pipeline_parallel_size=1,
        expert_parallel_size=1,
        fp8_weight_sync_mode=None,
        weight_sync_backend="nccl",
        engine_init_kwargs={},
        tensor_parallel_size=4,
        data_parallel_size=1,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        enforce_eager=False,
        max_num_batched_tokens=4096,
        model_dtype="bfloat16",
    )
    return NS(trainer=trainer, generator=NS(inference_engine=engine, sampling_params=NS(temperature=1.0)))


# -- the choice, as SkyRL's configuration states it -------------------------------------------------


def test_the_default_is_the_incumbent_stack(monkeypatch):
    """No field, no folder: every shipped deployment keeps building the ``Stack``."""
    monkeypatch.setattr("isoexec.models.config_for", lambda path: NS(layers=[]))
    cfg = config()
    assert not hasattr(cfg.trainer, tier.CONFIG_FIELD)
    assert tier.declared(cfg.trainer) is None
    assert resolve(cfg).component_model is None
    assert tier.name(None) == "stack"


def test_a_named_folder_is_the_component_tier(monkeypatch):
    monkeypatch.setattr("isoexec.models.config_for", lambda path: NS(layers=[]))
    cfg = config()
    setattr(cfg.trainer, tier.CONFIG_FIELD, FOLDER)
    assert tier.declared(cfg.trainer) == FOLDER
    assert resolve(cfg).component_model == FOLDER
    assert tier.name(FOLDER) == "component"


def test_a_folder_without_isoexec_is_refused_by_name():
    cfg = config()
    cfg.trainer.enable_isoexec = False
    setattr(cfg.trainer, tier.CONFIG_FIELD, FOLDER)
    with pytest.raises(ValueError, match=r"trainer\.enable_isoexec"):
        tier.declared(cfg.trainer)
    with pytest.raises(ValueError, match=tier.CONFIG_PATH.replace(".", r"\.")):
        resolve(cfg)


@pytest.mark.parametrize("value", [True, "", "   ", 3])
def test_a_folder_that_is_not_a_module_path_is_refused(value):
    cfg = config()
    setattr(cfg.trainer, tier.CONFIG_FIELD, value)
    with pytest.raises(ValueError, match="names the model folder"):
        tier.declared(cfg.trainer)


def test_skyrl_ships_the_field_the_launcher_reads():
    """The knob is real configuration, not an attribute this package invents on a namespace.

    Skipped, never passed vacuously, when the top-level name ``skyrl`` resolves to THIS package:
    collecting this directory puts ``isoexec/integrations`` on ``sys.path``, and from there
    ``import skyrl`` finds ``isoexec.integrations.skyrl``. Rather than mutate a shared ``sys.path``
    and ``sys.modules`` mid-suite -- pollution that would surface as an unrelated failure three
    files later -- the same assertion is made against the real config by the launcher proof, which
    runs outside pytest.
    """
    skyrl = pytest.importorskip("skyrl")
    if "isoexec" in (getattr(skyrl, "__file__", "") or ""):
        pytest.skip("the name 'skyrl' resolves to isoexec.integrations.skyrl under this collection")
    from skyrl.train.config import SkyRLTrainConfig

    assert getattr(SkyRLTrainConfig.from_cli_overrides({}).trainer, tier.CONFIG_FIELD) is None
    named = SkyRLTrainConfig.from_cli_overrides({tier.CONFIG_PATH: FOLDER})
    assert getattr(named.trainer, tier.CONFIG_FIELD) == FOLDER


# -- the engine's half of the same choice -------------------------------------------------------------


def test_the_engines_door_carries_the_same_folder():
    from isoexec.runtimes.vllm.registration import COMPONENT_MODEL_KEY, component_model_folder

    additional = {"isoexec": {"score_temperature": 1.0}}
    tier.declare_to_engine(additional, None)
    assert COMPONENT_MODEL_KEY not in additional["isoexec"]
    assert component_model_folder(NS(additional_config=additional)) is None

    tier.declare_to_engine(additional, FOLDER)
    assert component_model_folder(NS(additional_config=additional)) == FOLDER


def test_a_second_declaration_at_the_engines_door_refuses_by_name():
    from isoexec.runtimes.vllm.registration import COMPONENT_MODEL_KEY

    # Engine on the component tier, trainer on the Stack.
    hand_set = {"isoexec": {COMPONENT_MODEL_KEY: FOLDER}}
    with pytest.raises(ValueError, match=tier.CONFIG_PATH.replace(".", r"\.")):
        tier.declare_to_engine(hand_set, None)
    # Both on the component tier, but of two different folders.
    with pytest.raises(ValueError, match="One run is one tier"):
        tier.declare_to_engine(hand_set, "isoexec.models.qwen3_5_9b_experimental")
    # The same folder twice is one declaration, not two.
    tier.declare_to_engine(hand_set, FOLDER)
    assert hand_set["isoexec"][COMPONENT_MODEL_KEY] == FOLDER


# -- what the trainer is handed --------------------------------------------------------------------


def _checkpoint(tmp_path):
    import json

    (tmp_path / "config.json").write_text(json.dumps(TINY_MOE_HF))
    return str(tmp_path)


def test_the_stack_tier_hands_the_host_no_model(tmp_path):
    assert tier.trainer_model(None, _checkpoint(tmp_path)) is None


def test_the_component_tier_hands_the_host_the_folders_own_meta_model(tmp_path):
    import importlib

    model = tier.trainer_model(FOLDER, _checkpoint(tmp_path))
    assert isinstance(model, importlib.import_module(FOLDER).Model)
    # Unplaced and on meta: `api.build` places it, and nothing here touches a device.
    assert all(p.device.type == "meta" for p in model.parameters())


def test_a_checkpoint_with_no_config_is_refused(tmp_path):
    with pytest.raises(ValueError, match="config.json"):
        tier.trainer_model(FOLDER, str(tmp_path))


def test_an_unimportable_folder_is_refused_by_the_same_door_the_engine_uses(tmp_path):
    from isoexec.models import ResolutionError

    with pytest.raises(ResolutionError, match="not importable"):
        tier.trainer_model("isoexec.models.no_such_folder_experimental", _checkpoint(tmp_path))


# -- the attestation, per tier -----------------------------------------------------------------------


def test_the_attestation_reads_the_stack_tiers_table():
    from isoexec.core.bindings import OpBinding, OpTable

    table = OpTable(
        {
            "norms.rms": OpBinding(fn=lambda x: x, impl_id="rms.v1", pins={"eps": 1e-6}),
            "gdn.chunk": OpBinding(fn=lambda x: x, impl_id="gdn.fused.v1", owns={"conv.short": "conv.fused.v1"}),
        }
    )
    assert tier.attested_ops(NS(ops=table), component=False) == {
        "norms.rms": "rms.v1",
        "gdn.chunk": "gdn.fused.v1",
        # An owned op is a real statement about what executes; the table's own reader saw it too.
        "conv.short": "conv.fused.v1",
    }


def test_the_attestation_reads_the_component_tiers_placed_tree(monkeypatch):
    """No ``ops`` attribute anywhere on the component model -- the tree IS the composition."""
    import importlib

    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.nn import place
    from isoexec.ops import _dispatch
    from isoexec.runtimes.parallel import trivial_placement

    # The reference composition, pinned as every other nn parity file pins it: the tiny geometry
    # has no sm90 kernel at width 32, and which kernels a real arch selects is not this subject.
    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
    folder = importlib.import_module(FOLDER)
    model = folder.Model(folder.import_hf(TINY_MOE_HF))
    assert not hasattr(model, "ops")
    place(model, trivial_placement(side="trainer"))
    attested = tier.attested_ops(model, component=True)
    assert attested and all(isinstance(op, str) and isinstance(impl, str) for op, impl in attested.items())
    # The same pairs `digests.execution` folds, read through the same adapter.
    from isoexec.checks.execution import records_from_tree

    assert attested == {record.op: record.impl for record in records_from_tree(model)}
