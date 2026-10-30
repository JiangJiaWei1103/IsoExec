"""Two full-parameter SGD updates with aux loss on the real one-H100 checkpoint.

Run as a module with --checkpoint and --out. Ordinary pytest requires the
ISOEXEC_QWEN15_CHECKPOINT environment variable and an SM90 GPU.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import time
from importlib.metadata import version
from pathlib import Path
from types import MethodType
from typing import Any

import pytest
import torch

from isoexec.model.v2.build import EagerV2Model, build_source
from isoexec.model.v2.source import ModelSource
from isoexec.models.v2.qwen2_moe.model import (
    Qwen2MoeDecoderLayer as Block, Qwen2MoeForCausalLM as Model,
)
from isoexec.nn import Attention, Component
from isoexec.nn.inspect import place, verify_placed
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement
from isoexec.runtimes.trainer_installs import compute_full_logprobs_for_check
from isoexec.schema import SequenceContext, make_sequence_context
from isoexec.storage import attach_packed_experts, attach_packed_proj, prepare_packed_storage

CHECKPOINT_REVISION = "1a758c50ecb6350748b9ce0a99d2352fd9fc11c9"
SOURCE = ModelSource("isoexec.models.v2.qwen2_moe")


def verify_receipt(receipt: dict[str, Any]) -> None:
    """Require actual two-update results, complete row equality and aux gradients."""
    if receipt.get("optimizer_updates") != 2 or receipt.get("weight_versions") != [0, 1, 2]:
        raise ValueError("Expected exactly W0 -> update -> W1 -> update -> W2")
    comparisons, steps = receipt.get("comparisons", []), receipt.get("steps", [])
    if len(comparisons) != 3 or len(steps) != 2:
        raise ValueError("Missing comparison or optimizer-step results")
    for weight_version, comparison in enumerate(comparisons):
        if (comparison.get("weight_version") != weight_version or comparison.get("rows", 0) != receipt.get("tokens")
                or comparison.get("rows", 0) < 1 or comparison.get("aux_layers") != 24
                or comparison.get("expert_forward_calls", 0) < 48
                or comparison.get("vocabulary") != 151936 or comparison.get("dtype") != "torch.float32"
                or comparison.get("mismatches") != 0 or not comparison.get("finite")
                or not comparison.get("aux_equal") or not comparison.get("weights_equal")):
            raise ValueError(f"Incomplete or unequal full-vocabulary comparison at W{weight_version}")
    for step in steps:
        if (not all(math.isfinite(step.get(key, math.nan)) for key in ("task_loss", "aux_loss", "total_loss"))
                or not step.get("finite_gradients") or not math.isfinite(step.get("aux_router_grad_norm", math.nan))
                or step.get("aux_router_grad_norm", 0) <= 0
                or not step.get("router_weights_changed") or step.get("expert_backward_calls", 0) < 1):
            raise ValueError("Optimizer step lacks finite loss/gradients, aux gradient or changed weights")
        if step.get("parameters_with_gradients", 0) != receipt.get("trainable_parameters"):
            raise ValueError("Full-parameter training requires gradients for the complete parameter inventory")
        if (step.get("training_forward_mismatches") != 0 or not step.get("training_aux_equal")
                or step.get("training_forward_rows") != receipt.get("tokens")):
            raise ValueError("The grad-enabled training forward must match the inference rows and aux")


def _sequence(ids: torch.Tensor):
    count = ids.numel()
    cu_cpu = torch.tensor([0, count], dtype=torch.int32)
    return make_sequence_context(torch.arange(count, device=ids.device), cu_cpu.to(ids.device),
        max_q=count, max_kv=count, input_ids=ids, cu_seqlens_cpu=cu_cpu)


def _memory() -> dict[str, int]:
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved(),
            "peak_allocated": torch.cuda.max_memory_allocated(), "device_free": free, "device_total": total}


@torch.no_grad()
def inference_model(trainer: EagerV2Model, raw: dict[str, Any], table: OpTable | None = None):
    """Independent weights, engine OPs and all rows selected for standalone scoring."""
    inference = SOURCE.build_meta(raw).eval()
    assert isinstance(inference, Model)
    # Keep an explicit-sequence numerical reference independent of capture.
    def forward(model: Model, input_ids: torch.Tensor, seq: SequenceContext):
        hidden = model.embed(input_ids)
        aux = {}
        for index, block in enumerate(model.layers):
            assert isinstance(block, Block)
            hidden = hidden + block.attn(block.attn_norm(hidden), seq)
            value, scores = block.mlp(block.mlp_norm(hidden), seq, return_aux=True)
            hidden = hidden + value
            aux[f"layers.{index}.mlp.router.scores_full"] = scores
        return model.head(model.norm(hidden)), aux

    inference.forward = MethodType(forward, inference)
    copied = {name: parameter.detach().clone() for name, parameter in trainer.runtime.module.named_parameters()}
    inference.load_state_dict(copied, strict=True, assign=True)
    del copied
    for module in inference.modules():
        if isinstance(module, Component):
            module.prepare_output_contract()
    table = OpTable() if table is None else table
    place(inference, trivial_placement(side="engine"), op_table=table)
    # This standalone full-sequence inference has no paged KV cache. Bind the
    # existing FA3 varlen operation explicitly; no vLLM lifecycle is claimed.
    for name, module in inference.named_modules():
        if isinstance(module, Attention):
            module.attach_core(table.bind("attention.core.gqa", site=name + ".core",
                                          inputs={"scale": module.scale, "head_dim": module.head_dim}))
    head = inference.get_submodule("head")
    from isoexec.nn import LMHead

    assert isinstance(head, LMHead)
    head.slots.lm_head_slice = table.bind("logprobs.lm_head_slice", site="head.lm_head_slice")
    head.slots.log_softmax = table.bind("logprobs.log_softmax", site="head.log_softmax")
    attach_packed_experts(inference)
    attach_packed_proj(inference)
    prepare_packed_storage(inference)
    if any(verify_placed(inference, required_only=True).values()):
        raise RuntimeError("Inference has unfilled numerical operations")
    return inference


@torch.no_grad()
def _compare(trainer: EagerV2Model, raw: dict[str, Any], ids: torch.Tensor, weight_version: int
             ) -> tuple[dict[str, Any], torch.Tensor, dict[str, torch.Tensor]]:
    from isoexec.ops.moe.moe_sm90.integration import stats

    before = stats()["after_fc2_forward"]
    training_logits = trainer(ids, _sequence(ids))
    training_rows, _ = compute_full_logprobs_for_check(training_logits.float())
    training_aux = {name: tensor.clone() for name, tensor in trainer.last_aux.items()}
    inference = inference_model(trainer, raw)
    trainer_weights = dict(trainer.runtime.module.named_parameters())
    equal_weights = all(torch.equal(value, trainer_weights[name]) for name, value in inference.named_parameters())
    inference_logits, inference_aux = inference(ids, _sequence(ids))
    if training_logits.shape != inference_logits.shape or tuple(training_logits.shape) != (ids.numel(), 151936):
        raise RuntimeError("Both forwards must cover every input token and vocabulary entry")
    inference_rows, _ = compute_full_logprobs_for_check(inference_logits.float())
    mismatch = training_rows.view(torch.int32) != inference_rows.view(torch.int32)
    result = {"weight_version": weight_version, "rows": training_rows.shape[0],
        "vocabulary": training_rows.shape[1], "dtype": str(training_rows.dtype),
        "mismatches": int(mismatch.sum().item()),
        "max_abs_difference": float((training_rows - inference_rows).abs().max().item()),
        "finite": bool(torch.isfinite(training_rows).all() and torch.isfinite(inference_rows).all()),
        "aux_layers": len(training_aux),
        "aux_equal": len(training_aux) == len(inference_aux) == 24 and training_aux.keys() == inference_aux.keys() and all(
            torch.equal(value, inference_aux[name]) for name, value in training_aux.items()),
        "weights_equal": equal_weights, "expert_forward_calls": stats()["after_fc2_forward"] - before,
        "memory": _memory()}
    if result["mismatches"] or not result["finite"] or not result["aux_equal"] or not equal_weights:
        raise RuntimeError("Full-row/aux comparison failed: " + json.dumps(result))
    return result, inference_rows.cpu(), {name: value.cpu() for name, value in inference_aux.items()}


def run_two_steps(checkpoint: Path, out: Path) -> dict[str, Any]:
    from megatron.core.transformer.moe.moe_utils import switch_load_balancing_loss_func
    from transformers import AutoTokenizer

    from isoexec.ops.moe.moe_sm90.integration import stats

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("This qualification requires exactly one SM90 GPU")
    if "H100" not in torch.cuda.get_device_name():
        raise RuntimeError("This qualification requires the requested H100")
    out.mkdir(parents=True, exist_ok=True)
    if checkpoint.name != CHECKPOINT_REVISION:
        raise ValueError("Use the pinned Hugging Face snapshot directory for this qualification")
    raw = json.loads((checkpoint / "config.json").read_text())
    definition = SOURCE.build_meta(raw)
    assert isinstance(definition, Model)
    config = definition.config
    if (config.num_hidden_layers, config.num_experts, config.hidden_size) != (24, 60, 2048):
        raise ValueError("The GPU qualification requires the full released checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    ids = tokenizer("The moon shines above the quiet city while people return home from work.",
                    return_tensors="pt")["input_ids"][0, :16].to("cuda")
    if ids.numel() < 2:
        raise ValueError("The next-token loss requires at least two tokens")
    receipt: dict[str, Any] = {"passed": False, "checkpoint_revision": CHECKPOINT_REVISION,
        "model": "Qwen/Qwen1.5-MoE-A2.7B", "gpu": torch.cuda.get_device_name(),
        "gpu_count": 1, "optimizer": "SGD", "learning_rate": 0.01, "momentum": 0,
        "aux_loss_coefficient": config.router_aux_loss_coef,
        "comparison": "complete FP32 vocabulary rows from separate trainer/engine forwards",
        "inference": "standalone full-sequence engine OPs with FA3 varlen attention",
        "native_skyrl_run": False, "negative_control": "not_run",
        "versions": {name: version(name) for name in ("torch", "triton", "flash-attn-3")},
        "input_ids_sha256": hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
        "tokens": ids.numel(),
        "optimizer_updates": 0, "weight_versions": [], "comparisons": [], "steps": []}
    started = time.monotonic()

    def save():
        receipt["elapsed_seconds"] = time.monotonic() - started
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    try:
        trainer = build_source(SOURCE, raw_config=raw, checkpoint=str(checkpoint), host="eager",
            placement=trivial_placement(side="trainer"), device=torch.device("cuda"),
            carrier_dtype=torch.bfloat16, max_tokens=128, deterministic_mode=True)
        assert isinstance(trainer, EagerV2Model)
        assert trainer.runtime.prepared.receipt is not None
        receipt["checkpoint_sha256"] = trainer.runtime.prepared.receipt.checkpoint_sha256
        optimizer = torch.optim.SGD(trainer.parameters(), lr=0.01, momentum=0, foreach=False)
        receipt["trainable_parameters"] = sum(1 for parameter in trainer.parameters() if parameter.requires_grad)
        if receipt["trainable_parameters"] != sum(1 for _ in trainer.parameters()):
            raise RuntimeError("The full-parameter experiment must not freeze model weights")
        routers = [parameter for name, parameter in trainer.named_parameters() if name.endswith("router.weight")]
        if len(routers) != 24:
            raise RuntimeError("The real model must expose all 24 trainable routers")
        for weight_version in range(3):
            optimizer.zero_grad(set_to_none=True)
            comparison, expected_rows, expected_aux = _compare(trainer, raw, ids, weight_version)
            receipt["comparisons"].append(comparison)
            receipt["weight_versions"].append(weight_version)
            trainer.runtime.last_aux = {}
            gc.collect()
            torch.cuda.empty_cache()
            save()
            if weight_version == 2:
                break
            before_training_memory = _memory()
            logits = trainer(ids, _sequence(ids))
            with torch.no_grad():
                rows, _ = compute_full_logprobs_for_check(logits.detach().float())
                training_mismatches = int((rows.cpu().view(torch.int32) != expected_rows.view(torch.int32)).sum().item())
                training_aux_equal = expected_aux.keys() == trainer.last_aux.keys() and all(
                    torch.equal(value, trainer.last_aux[name].detach().cpu()) for name, value in expected_aux.items())
                if training_mismatches or not training_aux_equal:
                    raise RuntimeError("Grad-enabled training differs from the independently scored inference forward")
                del rows, expected_rows, expected_aux
            layer_losses = []
            for scores in trainer.last_aux.values():
                choices = torch.topk(scores, config.num_experts_per_tok, dim=-1).indices
                layer_losses.append(switch_load_balancing_loss_func(
                    probs=scores, tokens_per_expert=torch.bincount(choices.flatten(), minlength=config.num_experts),
                    total_num_tokens=scores.shape[0], topk=config.num_experts_per_tok,
                    num_experts=config.num_experts, moe_aux_loss_coeff=1.0, fused=False,
                ))
            aux = torch.stack(layer_losses).sum()
            task = torch.nn.functional.cross_entropy(logits[:-1].float(), ids[1:])
            loss = task + config.router_aux_loss_coef * aux
            backward_before = stats()["after_fc2_backward"]
            aux_grads = torch.autograd.grad(aux, routers, retain_graph=True)
            aux_norm = float(torch.stack([gradient.float().square().sum() for gradient in aux_grads]).sum().sqrt().item())
            del aux_grads
            loss.backward()
            gradients = [parameter.grad for parameter in trainer.parameters() if parameter.grad is not None]
            if len(gradients) != receipt["trainable_parameters"]:
                raise RuntimeError("The full-parameter backward left trainable parameters without gradients")
            finite = all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
            if not finite or not math.isfinite(float(loss.item())) or aux_norm <= 0:
                raise RuntimeError("Nonfinite training result or absent aux-only router gradient")
            before_update = [parameter.detach().clone() for parameter in routers]
            optimizer.step()
            changed = any(not torch.equal(old, parameter) for old, parameter in zip(before_update, routers, strict=True))
            receipt["optimizer_updates"] += 1
            receipt["steps"].append({"step": weight_version + 1, "task_loss": float(task.item()),
                "aux_loss": float(aux.item()), "total_loss": float(loss.item()),
                "aux_router_grad_norm": aux_norm, "finite_gradients": finite,
                "parameters_with_gradients": len(gradients), "router_weights_changed": changed,
                "training_forward_mismatches": training_mismatches, "training_aux_equal": training_aux_equal,
                "training_forward_rows": ids.numel(), "before_training_memory": before_training_memory,
                "expert_backward_calls": stats()["after_fc2_backward"] - backward_before, "memory": _memory()})
            print(json.dumps(receipt["steps"][-1]), flush=True)
            del logits, aux, task, loss, gradients, before_update
            trainer.runtime.last_aux = {}
            save()
        verify_receipt(receipt)
        receipt["passed"] = True
        return receipt
    finally:
        save()


def test_real_checkpoint_two_steps(tmp_path):
    checkpoint = os.environ.get("ISOEXEC_QWEN15_CHECKPOINT")
    if not checkpoint or not torch.cuda.is_available():
        pytest.skip("Requires ISOEXEC_QWEN15_CHECKPOINT and one H100; not a CPU model qualification")
    assert run_two_steps(Path(checkpoint), tmp_path)["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run_two_steps(args.checkpoint, args.out)
