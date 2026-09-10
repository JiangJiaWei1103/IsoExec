"""Create a deterministic two-layer GLM fixture retaining the real MLA kernel geometry."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', default='/mnt/local_store/models/GLM-4.7-Flash')
    p.add_argument('--output', default='/mnt/local_store/isoexec-bringup/glm/tiny')
    args = p.parse_args()
    source, output = Path(args.source), Path(args.output)
    if output.resolve().is_relative_to(Path('/home/ray/default').resolve()):
        raise SystemExit('generated fixture belongs outside the source workspace')
    output.mkdir(parents=True, exist_ok=True)
    raw = json.loads((source / 'config.json').read_text())
    raw.update(hidden_size=256, num_hidden_layers=2, num_attention_heads=5, num_key_value_heads=5,
        q_lora_rank=128, intermediate_size=1024, moe_intermediate_size=256,
        n_routed_experts=8, num_experts_per_tok=2, num_nextn_predict_layers=0)
    import torch
    from safetensors.torch import save_file
    from isoexec.models.glm4_7_flash import config_from_hf, hf_dialect_map
    from isoexec.common import build_unified_model
    from isoexec.common.reference import reference_table, ref_rms
    from isoexec.common.bindings import OpBinding
    cfg = config_from_hf(raw)
    table = reference_table().with_entries({name: OpBinding(ref_rms, 'ref.rms', pins={'convention': 'rms'})
        for name in ('norms.rms.pre_attn', 'norms.rms.pre_mlp', 'norms.rms.final')})
    model = build_unified_model(cfg, table).to_empty(device='cpu')
    torch.manual_seed(947)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if 'norm' in name:
                parameter.fill_(1)
            elif name.endswith('expert_bias'):
                parameter.zero_()
            else:
                parameter.normal_(0, .02)
    params = dict(model.named_parameters())
    weights = {physical: params[logical].detach().contiguous() for logical, physical in hf_dialect_map(cfg).renames}
    save_file(weights, output / 'model.safetensors')
    (output / 'config.json').write_text(json.dumps(raw, indent=2))
    for filename in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'chat_template.jinja'):
        if (source / filename).exists() and not (output / filename).exists():
            (output / filename).symlink_to(source / filename)
    print(json.dumps({'fixture': str(output), 'seed': 947, 'tensors': len(weights),
                      'bytes': (output / 'model.safetensors').stat().st_size}))


if __name__ == '__main__':
    main()
