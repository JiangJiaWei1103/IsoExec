#!/usr/bin/env python
"""Write tiny, seeded, random-weight Qwen3.5 checkpoints in exact HF format (M0 oracle inputs).

The configs are built from the REAL transformers config classes (``Qwen3_5MoeConfig`` /
``Qwen3_5Config``) with the same nested ``text_config`` + ``vision_config`` shape as the released
checkpoints. The weights are the real model class's ``state_dict()`` written straight to safetensors,
NOT via ``save_pretrained``: transformers 5.x reverts fused MoE experts to the legacy per-expert
layout on save (``experts.<i>.gate_proj.weight``), whereas the released Qwen3.5 checkpoints -- and
the megatron-bridge ``FusedGatedExpertMapping`` the trainer loads through -- use the fused
``experts.gate_up_proj [E, 2I, H]`` / ``experts.down_proj [E, H, I]`` tensors. Writing the in-memory
state_dict gives exactly the released key set (``model.language_model.layers.*``, ``model.visual.*``,
``lm_head.weight``); the key PATTERNS are diffed against the real 35B-A3B index when it is on disk.
Per-tensor dtypes follow the released checkpoint too: everything bf16 except ``linear_attn.A_log``
and ``linear_attn.norm.weight`` (fp32). MTP weights (``mtp.*``) are deliberately absent: the trainer
drops MTP (``mtp_num_layers=None``) and the text bridge never asks for them.

A tiny WordLevel tokenizer with exactly ``vocab_size`` tokens is saved beside the weights so
``get_tokenizer`` / vLLM can load the directory.

Run (CPU only, no GPU needed):

    source /mnt/local_store/isoexec-bringup/env.sh
    $PY examples/validation/make_tiny_qwen35.py --variant moe --out /mnt/local_store/isoexec-fixtures/tiny_qwen35_moe
    $PY examples/validation/make_tiny_qwen35.py --variant dense --out /mnt/local_store/isoexec-fixtures/tiny_qwen35_dense

Every dimension is a CLI flag so a kernel minimum can be honoured without editing the file; the
values actually used are frozen into ``manifest.json`` (with the seed and per-file sha256).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time

import torch

# --------------------------------------------------------------------------------------------------
# Text-config dims. These are the M0 spec; overridable from the CLI.
# --------------------------------------------------------------------------------------------------
COMMON_TEXT = dict(
    hidden_size=256,
    num_hidden_layers=4,
    full_attention_interval=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    attn_output_gate=True,
    attention_bias=False,
    attention_dropout=0.0,
    linear_num_key_heads=4,
    linear_num_value_heads=8,
    linear_key_head_dim=32,
    linear_value_head_dim=32,
    linear_conv_kernel_dim=4,
    vocab_size=2048,
    rms_norm_eps=1e-6,
    hidden_act="silu",
    initializer_range=0.02,
    max_position_embeddings=4096,
    mtp_num_hidden_layers=1,
    mtp_use_dedicated_embeddings=False,
    mamba_ssm_dtype="float32",
    use_cache=True,
    tie_word_embeddings=False,
)
ROPE = {
    "rope_theta": 10_000_000,
    "partial_rotary_factor": 0.25,
    "mrope_interleaved": True,
    "mrope_section": [3, 3, 2],
    "rope_type": "default",
}
MOE_TEXT = dict(
    num_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=128,
    shared_expert_intermediate_size=128,
    mlp_only_layers=[],
    router_aux_loss_coef=0.001,
)
DENSE_TEXT = dict(intermediate_size=512)

# The vision tower is dropped by the trainer (language_model_only=true); keep it minimal but real
# so the checkpoint has the same top-level shape (and key namespace) as a released one.
TINY_VISION = dict(
    depth=1,
    hidden_size=32,
    intermediate_size=64,
    num_heads=2,
    in_channels=3,
    patch_size=16,
    spatial_merge_size=2,
    temporal_patch_size=2,
    num_position_embeddings=16,
    deepstack_visual_indexes=[],
    hidden_act="gelu_pytorch_tanh",
    initializer_range=0.02,
)

# HF repos whose safetensors index the key patterns are diffed against (HF_HOME cache, if present).
REAL_REPO = {"moe": "models--Qwen--Qwen3.5-35B-A3B-Base", "dense": "models--Qwen--Qwen3.5-9B"}

# Special-token ids, all < vocab_size. Mirrors the released config's key set.
SPECIAL = dict(
    pad_token_id=0,
    eos_token_id=1,
    bos_token_id=None,
    vision_start_token_id=2040,
    vision_end_token_id=2041,
    image_token_id=2042,
    video_token_id=2043,
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_tokenizer(vocab_size: int, out: str):
    """A WordLevel tokenizer with exactly ``vocab_size`` ids: <pad>=0, <eos>=1, t2..t(V-1)."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<eos>": 1}
    for i in range(2, vocab_size):
        vocab[f"t{i}"] = i
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<eos>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<eos>",
        model_max_length=COMMON_TEXT["max_position_embeddings"],
    )
    fast.save_pretrained(out)
    return fast


def make_config(variant: str, text_overrides: dict):
    from transformers import Qwen3_5Config, Qwen3_5MoeConfig

    text = dict(COMMON_TEXT)
    text.update(MOE_TEXT if variant == "moe" else DENSE_TEXT)
    text.update(text_overrides)
    n = text["num_hidden_layers"]
    k = text["full_attention_interval"]
    text["layer_types"] = ["full_attention" if (i + 1) % k == 0 else "linear_attention" for i in range(n)]
    text["rope_parameters"] = dict(ROPE)
    text["eos_token_id"] = SPECIAL["eos_token_id"]
    text["pad_token_id"] = SPECIAL["pad_token_id"]
    text["dtype"] = "bfloat16"
    vision = dict(TINY_VISION, out_hidden_size=text["hidden_size"])
    cls = Qwen3_5MoeConfig if variant == "moe" else Qwen3_5Config
    cfg = cls(
        text_config=text,
        vision_config=vision,
        tie_word_embeddings=False,
        **{k: v for k, v in SPECIAL.items() if v is not None and k not in ("bos_token_id",)},
    )
    cfg.architectures = [
        "Qwen3_5MoeForConditionalGeneration" if variant == "moe" else "Qwen3_5ForConditionalGeneration"
    ]
    cfg.dtype = torch.bfloat16
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=("moe", "dense"), required=True)
    ap.add_argument("--out", required=True, help="checkpoint directory (created; must not be under /home/ray/default)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a text_config dim, e.g. --set linear_key_head_dim=64 (JSON-parsed value)",
    )
    ap.add_argument("--force", action="store_true", help="overwrite an existing checkpoint directory")
    ap.add_argument(
        "--real-index",
        default=None,
        help="model.safetensors.index.json of the released checkpoint to diff key patterns against",
    )
    args = ap.parse_args()

    if os.path.abspath(args.out).startswith("/home/ray/default"):
        print("REFUSAL: checkpoints must not be written under /home/ray/default (synced dir)", file=sys.stderr)
        return 2
    if os.path.exists(os.path.join(args.out, "config.json")) and not args.force:
        print(f"REFUSAL: {args.out} already holds a checkpoint; pass --force to overwrite", file=sys.stderr)
        return 2

    overrides = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        overrides[k] = json.loads(v)

    from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5MoeForConditionalGeneration

    torch.manual_seed(args.seed)
    cfg = make_config(args.variant, overrides)
    cls = Qwen3_5MoeForConditionalGeneration if args.variant == "moe" else Qwen3_5ForConditionalGeneration
    t0 = time.time()
    # Random init on CPU under the seed; then cast to bf16 (the checkpoint dtype) before saving.
    model = cls(cfg).to(torch.bfloat16)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[tiny-qwen35] built {cls.__name__} params={n_params:,} in {time.time() - t0:.1f}s", flush=True)

    os.makedirs(args.out, exist_ok=True)
    cfg.save_pretrained(args.out)
    state = {}
    for k, v in model.state_dict().items():
        if k.startswith("mtp."):
            continue  # dropped by the trainer; absent by design (see module docstring)
        keep_fp32 = k.endswith("linear_attn.A_log") or k.endswith("linear_attn.norm.weight")
        state[k] = v.detach().to(torch.float32 if keep_fp32 else torch.bfloat16).contiguous()
    from safetensors.torch import save_file

    save_file(state, os.path.join(args.out, "model.safetensors"), metadata={"format": "pt"})
    build_tokenizer(cfg.text_config.vocab_size, args.out)

    # The checkpoint must load back through the real HF class (the same loader path the released
    # checkpoints take), or it is not an HF checkpoint.
    reloaded_model = cls.from_pretrained(args.out, dtype=torch.bfloat16)
    for k, v in reloaded_model.state_dict().items():
        if k.startswith("mtp."):
            continue
        assert k in state, f"reloaded key {k} not in the written state_dict"
        assert torch.equal(v.to(state[k].dtype), state[k]), f"reloaded {k} differs from what was written"
    del reloaded_model

    # Round-trip the saved config through the SAME path the trainer uses (AutoConfig), so the
    # manifest records what a reader sees, not what we meant to write.
    from transformers import AutoConfig

    reloaded = AutoConfig.from_pretrained(args.out)
    assert reloaded.architectures == cfg.architectures, reloaded.architectures
    assert reloaded.tie_word_embeddings is False

    files = sorted(f for f in os.listdir(args.out) if f.endswith(".safetensors"))
    from safetensors import safe_open

    key_index = {}
    for f in files:
        with safe_open(os.path.join(args.out, f), framework="pt") as sf:
            for k in sf.keys():
                key_index[k] = [f, list(sf.get_slice(k).get_shape()), str(sf.get_slice(k).get_dtype())]

    manifest = {
        "variant": args.variant,
        "architectures": cfg.architectures,
        "seed": args.seed,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "n_params": n_params,
        "text_config": reloaded.text_config.to_dict(),
        "vision_config": reloaded.vision_config.to_dict(),
        "dim_overrides": overrides,
        "safetensors": {f: sha256_file(os.path.join(args.out, f)) for f in files},
        "keys": key_index,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    print(f"[tiny-qwen35] wrote {args.out}: {len(files)} safetensors, {len(key_index)} tensors", flush=True)
    for f in files:
        print(f"  {f}  sha256={manifest['safetensors'][f]}")
    lm_keys = [k for k in key_index if k.startswith("model.language_model.")]
    vis_keys = [k for k in key_index if k.startswith("model.visual.")]
    print(
        f"  language_model keys={len(lm_keys)} visual keys={len(vis_keys)} other={len(key_index) - len(lm_keys) - len(vis_keys)}"
    )

    # Key-pattern diff against the released checkpoint, when its HF snapshot is on disk.
    real = args.real_index
    if real is None:
        import glob

        hits = glob.glob(
            os.path.join(
                os.environ.get("HF_HOME", ""),
                "hub",
                REAL_REPO[args.variant],
                "snapshots",
                "*",
                "model.safetensors.index.json",
            )
        )
        real = hits[0] if hits else None
    if real and os.path.isfile(real):
        with open(real) as fh:
            real_keys = json.load(fh)["weight_map"].keys()

        def pat(k: str) -> str:
            return re.sub(r"\.\d+\.", ".N.", k)

        rp, tp = {pat(k) for k in real_keys}, {pat(k) for k in key_index}
        only_real = sorted(p for p in rp - tp if not p.startswith("mtp."))
        only_tiny = sorted(tp - rp)
        print(f"  key-pattern diff vs {real}: only_real(non-mtp)={only_real} only_tiny={only_tiny}")
        manifest["key_pattern_diff_vs_real"] = {"index": real, "only_real_non_mtp": only_real, "only_tiny": only_tiny}
        with open(os.path.join(args.out, "manifest.json"), "w") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
        if only_real or only_tiny:
            print("  WARNING: tiny checkpoint key patterns differ from the released checkpoint", file=sys.stderr)
            return 1
    else:
        print("  (no released-checkpoint index found; key-pattern diff skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
