"""MiMo host selection and normalization metadata without starting runtime workers."""
import json
from pathlib import Path
from isoexec.models.mimo_7b import import_hf
from isoexec.schema import Axis, Placement

RAW = json.loads((Path(__file__).parent / 'config.json').read_text())


def test_dense_engine_protocol_and_plain_gamma_preserved():
    """Engine routing and the constructed model agree on MiMo's plain-gamma norms."""
    from isoexec.runtimes.vllm.registration import capabilities_for_config, arch_name_for
    from isoexec.models.mimo_7b import Model, model_config_from_hf
    from isoexec.nn import place, resolved_ops
    from isoexec.ops.table import OpTable

    cfg = import_hf(RAW)
    assert not capabilities_for_config(cfg).is_hybrid
    assert arch_name_for(capabilities_for_config(cfg)) == 'IsoExecUnifiedModelForCausalLM'
    model = Model(model_config_from_hf(RAW))
    one = Axis(1, 0, None)
    placement = Placement(tp=one, ep=one, dp=one, pp=one, etp=one, cp=one,
                          side="trainer", leaves=8)
    place(model, placement, op_table=OpTable(mode="reference"))
    norms = [binding for slots in resolved_ops(model).values()
             for binding in slots.values() if binding.op.startswith("norms.rms.")]
    assert norms
    assert {binding.inputs["convention"] for binding in norms} == {"rms"}


def test_biased_qkv_tp_shards_match_projection_rows():
    from isoexec.runtimes.parallel import shard_plan
    cfg = import_hf(RAW)
    one = Axis(1, 0, None)
    group = object()
    for degree in (1, 2, 4, 8):
        for rank in range(degree):
            tp = Axis(degree, rank, group if degree > 1 else None)
            placement = Placement(tp=tp, ep=one, dp=one, pp=one, etp=tp, cp=one,
                                  side='trainer', leaves=8)
            plan = shard_plan(cfg, placement)
            for role in ('q', 'k', 'v'):
                weight = plan[f'lm.layers.0.mixer.{role}']
                bias = plan[f'lm.layers.0.mixer.{role}_bias']
                assert bias.local_shape == (weight.local_shape[0],)
