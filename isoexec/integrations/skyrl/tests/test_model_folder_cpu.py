"""The SkyRL launcher's model FOLDER: routed from the checkpoint, and the same one on both sides.

``integrations/skyrl/model_folder.py`` is where a SkyRL run resolves the model folder its two processes
build from. These are its four obligations: the folder is read off the CHECKPOINT and is not a
deployment field; the trainer's ``api.build(component_model=)`` and the engine's
``additional_config["isoexec"]["component_model"]`` are handed the SAME folder; a hand-set,
disagreeing declaration at the engine's own door refuses by name; and the attestation the worker
logs is read off the placed tree, which is the composition.
"""

import json
from types import SimpleNamespace as NS

import pytest

from isoexec.integrations.skyrl import model_folder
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


def _checkpoint(tmp_path, raw=TINY_MOE_HF):
    (tmp_path / "config.json").write_text(json.dumps(raw))
    return str(tmp_path)


# -- the folder is a fact about the checkpoint ------------------------------------------------------


def test_the_folder_is_routed_from_the_checkpoint(tmp_path):
    assert model_folder.resolve(_checkpoint(tmp_path)) == FOLDER


def test_it_is_the_component_half_of_the_routing_the_carrier_config_already_uses(tmp_path):
    """``models._folder_for`` and ``models.component_folder_for`` answer off ONE architecture fact.

    Not a second predicate over the same file: if these two could disagree, a run would carry a
    carrier ``ModelConfig`` describing one model and a tree composing another, and the mcore
    schedule would cut a pipeline the tensors do not have.
    """
    from isoexec.models import COMPONENT_FOLDERS, _folder_for, raw_config_for

    raw = raw_config_for(_checkpoint(tmp_path))
    assert model_folder.resolve(_checkpoint(tmp_path)) == f"isoexec.models.{COMPONENT_FOLDERS[_folder_for(raw)]}"


def test_the_resolved_deployment_record_carries_no_folder(monkeypatch, tmp_path):
    """``IsoExecConfig`` states what the DEPLOYMENT chose. The folder is not one of those things,
    so it is not carried: each host routes the one checkpoint at its own door, through the one
    function, and a record that also held the answer would be a second place for it to be wrong."""
    from types import SimpleNamespace

    monkeypatch.setattr("isoexec.models.config_for", lambda path: SimpleNamespace(layers=[]))
    options = resolve(config())
    assert options is not None
    assert not hasattr(options, "component_model")


def test_there_is_no_deployment_field_for_the_folder():
    """The run has one model tier, so there is nothing for an operator to select. A field that
    could name a different folder could only ever name a wrong one."""
    assert not hasattr(model_folder, "CONFIG_FIELD")
    assert not hasattr(model_folder, "declared")
    # ...and the module that held the choice is not called ``tier`` any more either.
    import importlib

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("isoexec.integrations.skyrl.tier")


def test_the_retired_tier_field_refuses_rather_than_being_ignored():
    """SkyRL still ships the field. A setting this package silently stopped honouring is the one
    thing a retired knob must not be: the operator who wrote it would believe it took."""
    cfg = config()
    model_folder.refuse_retired_field(cfg.trainer)  # unset: nothing to refuse

    for value in (FOLDER, "isoexec.models.qwen3_5_9b_experimental"):
        setattr(cfg.trainer, model_folder.RETIRED_FIELD, value)
        with pytest.raises(ValueError, match=model_folder.RETIRED_PATH.replace(".", r"\.")):
            model_folder.refuse_retired_field(cfg.trainer)
        with pytest.raises(ValueError, match="routed from the checkpoint"):
            resolve(cfg)

    # ...and beside enable_isoexec=false too: that run also believes it selected something.
    cfg.trainer.enable_isoexec = False
    with pytest.raises(ValueError, match=model_folder.RETIRED_PATH.replace(".", r"\.")):
        resolve(cfg)


def test_skyrl_still_ships_the_field_this_refusal_is_for():
    """Skipped, never passed vacuously, when the top-level name ``skyrl`` resolves to THIS package:
    collecting this directory puts ``isoexec/integrations`` on ``sys.path``, and from there
    ``import skyrl`` finds ``isoexec.integrations.skyrl``. When SkyRL drops the field this case
    goes, and so does :func:`model_folder.refuse_retired_field`."""
    skyrl = pytest.importorskip("skyrl")
    if "isoexec" in (getattr(skyrl, "__file__", "") or ""):
        pytest.skip("the name 'skyrl' resolves to isoexec.integrations.skyrl under this collection")
    from skyrl.train.config import SkyRLTrainConfig

    trainer = SkyRLTrainConfig.from_cli_overrides({}).trainer
    assert hasattr(trainer, model_folder.RETIRED_FIELD) and getattr(trainer, model_folder.RETIRED_FIELD) is None


def test_a_checkpoint_with_no_config_is_refused(tmp_path):
    with pytest.raises(ValueError, match="config.json"):
        model_folder.resolve(str(tmp_path))


def test_a_checkpoint_no_folder_claims_is_refused(tmp_path):
    from isoexec.models import ResolutionError

    path = _checkpoint(tmp_path, {"model_type": "llama", "hidden_size": 4096})
    with pytest.raises(ResolutionError, match="no model folder claims this checkpoint"):
        model_folder.resolve(path)


# -- the engine's half of the same answer -------------------------------------------------------------


def test_the_engine_reaches_the_same_folder_from_the_same_checkpoint(tmp_path):
    """Nothing is DECLARED to the engine. It is pointed at the same checkpoint and routes it through
    the same ``models.component_folder_for``, so the two sides cannot name two models -- and a
    launcher that restated the folder at the engine's door would be a second place to be wrong."""
    from types import SimpleNamespace

    from isoexec.runtimes.sglang.wrapper import component_model_folder as sglang_folder
    from isoexec.runtimes.vllm.registration import component_model_folder as vllm_folder

    path = _checkpoint(tmp_path)
    assert vllm_folder(SimpleNamespace(additional_config=None), path) == FOLDER
    assert sglang_folder(SimpleNamespace(), path) == FOLDER
    assert model_folder.resolve(path) == FOLDER


def test_the_launcher_writes_no_model_folder_at_the_engines_door():
    """The knob is gone from this side entirely: there is no ``declare_to_engine``."""
    assert not hasattr(model_folder, "declare_to_engine")


def test_a_disagreeing_key_at_the_engines_door_refuses_by_name(tmp_path):
    """Both engines still READ an explicitly-set key -- a deployment may have one -- and refuse it
    when it names a different model than the checkpoint routes to."""
    from types import SimpleNamespace

    from isoexec.runtimes.engine_ops import BindingError
    from isoexec.runtimes.vllm.registration import COMPONENT_MODEL_KEY, component_model_folder

    path = _checkpoint(tmp_path)
    agreeing = SimpleNamespace(additional_config={"isoexec": {COMPONENT_MODEL_KEY: FOLDER}})
    assert component_model_folder(agreeing, path) == FOLDER
    other = SimpleNamespace(
        additional_config={"isoexec": {COMPONENT_MODEL_KEY: "isoexec.models.qwen3_5_9b_experimental"}}
    )
    with pytest.raises(BindingError, match="two models in one run"):
        component_model_folder(other, path)


# -- what the trainer is handed --------------------------------------------------------------------


def test_the_trainer_is_handed_the_folders_own_meta_model(tmp_path):
    import importlib

    model = model_folder.build(_checkpoint(tmp_path))
    assert isinstance(model, importlib.import_module(FOLDER).Model)
    # Unplaced and on meta: `api.build` places it, and nothing here touches a device.
    assert all(p.device.type == "meta" for p in model.parameters())


def test_the_trainer_model_is_built_from_the_folder_both_sides_route_to(tmp_path):
    """The invariant the whole module exists for: one checkpoint, one folder, both hosts."""
    import importlib
    from types import SimpleNamespace

    from isoexec.runtimes.vllm.registration import component_model_folder

    path = _checkpoint(tmp_path)
    engine_folder = component_model_folder(SimpleNamespace(additional_config=None), path)
    assert isinstance(model_folder.build(path), importlib.import_module(engine_folder).Model)


def test_the_host_refuses_a_build_with_no_model():
    """``api.build(host='megatron')`` has no model of its own to fall back to."""
    from isoexec import api

    assert "component_model" in api.BUILD_OPTS["megatron"]
    assert "table" not in api.BUILD_OPTS["megatron"]
    with pytest.raises(api.ApiError, match="needs component_model="):
        api._build_megatron(None, placement=None, weights=None, device=None, carrier=None)


# -- the attestation ---------------------------------------------------------------------------------


def test_the_attestation_reads_the_placed_tree(monkeypatch):
    """No ``ops`` attribute anywhere on the model -- the tree IS the composition."""
    import importlib

    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.nn import place
    from isoexec.ops import _dispatch
    from isoexec.runtimes.parallel import trivial_placement

    # The reference composition, pinned as every other nn file pins it: the tiny geometry has no
    # sm90 kernel at width 32, and which kernels a real arch selects is not this subject.
    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
    folder = importlib.import_module(FOLDER)
    model = folder.Model(folder.import_hf(TINY_MOE_HF))
    assert not hasattr(model, "ops")
    place(model, trivial_placement(side="trainer"))
    attested = model_folder.attested_ops(model)
    assert attested and all(isinstance(op, str) and isinstance(impl, str) for op, impl in attested.items())
    # The same pairs `digests.execution` folds, read through the same adapter.
    from isoexec.checks.execution import records_from_tree

    assert attested == {record.op: record.impl for record in records_from_tree(model)}
