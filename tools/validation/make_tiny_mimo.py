"""Create a deterministic tiny MiMo-dialect checkpoint (attention-only, untied, no MTP).

The campaign needs an attention-only model that is small enough for every context-parallel and
pipeline-parallel row: CP does not shard parameters, so MiMo-7B's trainer state does not fit the
80 GB GPUs those rows run on. The fixture keeps MiMo-7B's attention geometry (head_dim 128, 4:1
grouped-query ratio, biased QKV, full default RoPE, SiLU gated MLP) and its vocabulary, and shrinks
depth and width. Weights are random (seeded); evidence from it covers distributed and numerical
correctness, never model quality.

Pure torch + safetensors: tensor names and shapes follow ``isoexec.models.mimo_7b.weights
.hf_dialect_map`` / the released checkpoint layout, so it runs where IsoExec's kernels do not
import. ``--verify`` re-imports the written config through IsoExec's strict importer and checks
every logical tensor of the dialect map is present with the expected shape.

Small source files (config, remote-code modules, tokenizer) are taken from ``--source``, a local
snapshot directory of XiaomiMiMo/MiMo-7B-RL (no weights needed).
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

TINY = dict(hidden_size=1024, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
            head_dim=128, intermediate_size=2752, num_nextn_predict_layers=0)
COPY = ("configuration_mimo.py", "modeling_mimo.py", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "vocab.json", "merges.txt", "added_tokens.json",
        "generation_config.json", "chat_template.jinja")
SEED = 20260918


def shapes(cfg: dict) -> dict[str, tuple[int, ...]]:
    h, n, v = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["vocab_size"]
    nq, nk, d, i = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["intermediate_size"]
    out = {"model.embed_tokens.weight": (v, h), "model.norm.weight": (h,), "lm_head.weight": (v, h)}
    for layer in range(n):
        p = f"model.layers.{layer}"
        out[f"{p}.input_layernorm.weight"] = (h,)
        out[f"{p}.post_attention_layernorm.weight"] = (h,)
        for role, heads in (("q", nq), ("k", nk), ("v", nk)):
            out[f"{p}.self_attn.{role}_proj.weight"] = (heads * d, h)
            out[f"{p}.self_attn.{role}_proj.bias"] = (heads * d,)
        out[f"{p}.self_attn.o_proj.weight"] = (h, nq * d)
        out[f"{p}.mlp.gate_proj.weight"] = (i, h)
        out[f"{p}.mlp.up_proj.weight"] = (i, h)
        out[f"{p}.mlp.down_proj.weight"] = (h, i)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True, help="local snapshot dir of XiaomiMiMo/MiMo-7B-RL (small files)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--verify", action="store_true", help="re-import through IsoExec's strict importer")
    a = ap.parse_args()

    import torch
    from safetensors.torch import save_file

    raw = json.loads((a.source / "config.json").read_text())
    if raw.get("model_type") != "mimo" or raw.get("architectures") != ["MiMoForCausalLM"]:
        raise SystemExit(f"--source is not a MiMo checkpoint: {raw.get('model_type')!r} {raw.get('architectures')!r}")
    raw.update(TINY)
    raw["tie_word_embeddings"] = False
    a.output.mkdir(parents=True, exist_ok=True)

    gen = torch.Generator().manual_seed(SEED)
    tensors = {}
    for name, shape in shapes(raw).items():
        if name.endswith("layernorm.weight") or name == "model.norm.weight":
            t = torch.ones(shape, dtype=torch.bfloat16)
        elif name.endswith(".bias"):
            t = torch.zeros(shape, dtype=torch.bfloat16)
        else:
            t = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        tensors[name] = t.contiguous()
    save_file(tensors, str(a.output / "model.safetensors"), metadata={"format": "pt"})
    (a.output / "config.json").write_text(json.dumps(raw, indent=2))
    for filename in COPY:
        if (a.source / filename).exists():
            shutil.copyfile(a.source / filename, a.output / filename)

    digest = hashlib.sha256((a.output / "model.safetensors").read_bytes()).hexdigest()
    report = {"fixture": str(a.output), "seed": SEED, "tensors": len(tensors), "parameters": sum(t.numel() for t in tensors.values()),
              "bytes": (a.output / "model.safetensors").stat().st_size, "safetensors_sha256": digest, "geometry": TINY,
              "vocab_size": raw["vocab_size"]}
    if a.verify:
        from isoexec.models.mimo_7b.config import import_hf
        from isoexec.models.mimo_7b.weights import hf_dialect_map

        cfg = import_hf(json.loads((a.output / "config.json").read_text()))
        wanted = {hf for _, hf in hf_dialect_map(cfg).renames}
        missing, extra = sorted(wanted - set(tensors)), sorted(set(tensors) - wanted)
        if missing or extra:
            raise SystemExit(f"dialect mismatch: missing {missing[:3]} extra {extra[:3]}")
        report["verified_model_id"] = cfg.model_id
    (a.output / "tiny-mimo-manifest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
