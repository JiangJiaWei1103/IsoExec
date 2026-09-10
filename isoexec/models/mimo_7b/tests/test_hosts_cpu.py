"""MiMo host selection and normalization metadata without starting runtime workers."""
import json
from pathlib import Path
from isoexec.models.mimo_7b import import_hf
from isoexec.schema import Axis, Placement

RAW = json.loads((Path(__file__).parent / 'config.json').read_text())


def test_dense_engine_protocol_and_plain_gamma_preserved():
    from isoexec.runtimes.vllm.registration import capabilities_for_config, arch_name_for
    from isoexec.runtimes.eager.host import trainer_op_table
    from isoexec.runtimes.vllm.wrapper import engine_fused_norm_rope
    cfg = import_hf(RAW)
    assert not capabilities_for_config(cfg).is_hybrid
    assert arch_name_for(capabilities_for_config(cfg)) == 'IsoExecUnifiedModelForCausalLM'
    base = trainer_op_table(cfg)
    entries = {op: base[op] for op in base.op_ids()}
    engine_fused_norm_rope(entries, base, cfg)
    for op in ('norms.rms.pre_attn', 'norms.rms.pre_mlp', 'norms.rms.final'):
        assert entries[op] is base[op]
        assert entries[op].pins['convention'] == 'rms'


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
