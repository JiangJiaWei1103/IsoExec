"""slime's Megatron actor with the native trainer model, weight source and pre-update gates.

slime keeps its rollout, loss, batching, training schedule, optimizer and native weight transport.
This actor replaces the model owner, supplies the weight source, compares full-vocabulary rows in the
independent log-prob pass before the update, checks gradient buffers before the optimizer, finishes
parameter writes after it, and writes machine-readable receipts under ``args.isoexec["gate_dir"]``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from slime.backends.megatron_utils.actor import MegatronTrainRayActor


class GateStream:
    """The native weight source as one update round streams it.

    With verification, the round streams the source twice: the engine copies on the first pass and
    compares the applied Parameter bytes on the second, over the same transport. Faults for the
    negative checks act here on every trainer rank alike.
    """

    def __init__(self, source, *, verify: bool, fault: str | None) -> None:
        self.source, self.verify, self.fault = source, verify, fault

    @property
    def metadata(self):
        return self.source.metadata

    def iter_full(self):
        for _ in range(2 if self.verify else 1):
            for index, (name, tensor) in enumerate(self.source.iter_full()):
                if self.fault == "drop_weight" and index == 0:
                    continue
                if self.fault == "stop_mid_round" and index == 1:
                    raise RuntimeError("injected fault: weight update stopped mid-round")
                yield name, tensor


class LiveWeights:
    """slime's ``TensorBackuper`` for an actor that keeps no other model: the live Parameters are the copy.

    slime backs up and restores the actor around reference/teacher forwards. With neither present the
    restore is the identity, and the native weight source streams the live Parameters, so a pinned host
    copy of the whole model per rank (14.3B parameters per DP replica for the MoE fixture) holds nothing.
    """

    def __init__(self, source_getter) -> None:
        del source_getter
        self._tags: list[str] = []

    @property
    def backup_tags(self) -> list[str]:
        return list(self._tags)

    def backup(self, tag: str) -> None:
        if tag != "actor":
            raise ValueError(f"the IsoExec slime actor keeps no {tag!r} weights")
        if tag not in self._tags:
            self._tags.append(tag)

    def restore(self, tag: str) -> None:
        if tag not in self._tags:
            raise ValueError(f"no {tag!r} weights were recorded")

    def get(self, tag: str):
        raise RuntimeError("no host copy of the actor weights: the native weight source streams live Parameters")


def engine_receipt(answer) -> dict[str, Any]:
    """One engine's weight-update receipt from its ``get_weights_by_name`` answer.

    With attention DP, SGLang answers once per DP rank; each answer already holds every engine rank's
    receipt (the model gathers over the whole engine), so they must agree.
    """
    parts = answer if answer and isinstance(answer[0], list) else [answer]
    receipts = [json.loads(bytes(part)) for part in parts]
    if any(receipt != receipts[0] for receipt in receipts):
        raise RuntimeError("attention-DP ranks of one engine returned different weight-update receipts")
    return receipts[0]


def _write(settings: dict[str, Any], name: str, payload: dict[str, Any]) -> None:
    path = Path(settings["gate_dir"]) / name
    path.write_text(json.dumps(payload, sort_keys=True, indent=1, default=str), encoding="utf-8")
    print(f"ISOEXEC_SLIME_RECEIPT {name} " + json.dumps(payload, sort_keys=True, default=str), flush=True)


class IsoExecMegatronTrainRayActor(MegatronTrainRayActor):
    """The slime actor whose model, optimizer and weight source are IsoExec's native ones."""

    def init(self, args, role, with_ref: bool = False, with_opd_teacher: bool = False):
        if with_ref or with_opd_teacher:
            raise ValueError("the IsoExec slime actor trains the actor alone: no reference or teacher model")
        from slime.backends.megatron_utils import actor as host

        original = host.TensorBackuper
        host.TensorBackuper = LiveWeights
        try:
            return super().init(args, role, with_ref, with_opd_teacher)
        finally:
            host.TensorBackuper = original

    def initialize_model_and_optimizer(self, args, role: str):
        from .megatron import initialize_model_and_optimizer

        self._successful_steps = 0
        self._syncs = 0
        self._rollout_id = None
        self._grad_receipt = None
        self._fingerprints = None
        return initialize_model_and_optimizer(args, role)

    def create_weight_updater(self):
        from isoexec.runtimes.megatron.weight_source import MegatronWeightSource
        from slime.backends.megatron_utils.update_weight import create_weight_updater

        settings = self.args.isoexec
        self._weight_source = MegatronWeightSource(self.model, torch.bfloat16)
        # The first metadata read gathers across PP. Every rank must participate,
        # before rank 0 alone reads it to write the sync receipt.
        self._weight_metadata = self._weight_source.metadata
        stream = GateStream(self._weight_source, verify=settings["verify_weights"], fault=settings["fault"])
        return create_weight_updater(
            self.args, self.model, weights_getter=lambda: self.weights_backuper.get("actor"),
            model_name=type(self.hf_config).__name__.lower(), quantization_config=None, weight_source=stream,
        )

    # -- optimizer --------------------------------------------------------------------------------

    def before_optimizer_step(self, optimizer, model) -> None:
        from .megatron import gradient_receipt, parameter_fingerprints

        inject = self.args.isoexec["fault"] == "nonfinite_grad"
        self._grad_receipt = gradient_receipt(model, inject_nonfinite=inject)
        self._fingerprints = parameter_fingerprints(model)

    def after_optimizer_step(self, optimizer, model, grad_norm) -> None:
        from isoexec.runtimes.megatron.optimizer import finish_native_optimizer_step

        from .megatron import parameter_fingerprints

        finish_native_optimizer_step(model)
        self._successful_steps += 1
        # Fingerprints taken before the step; a collision can only hide a change, never invent one.
        names = [name for chunk in model for name, _ in chunk.named_parameters()]
        differs = (parameter_fingerprints(model) != self._fingerprints).tolist()
        changed = [name for name, moved in zip(names, differs, strict=True) if moved]
        totals = torch.tensor([len(changed)], dtype=torch.long)
        dist.all_reduce(totals, group=_gloo())
        _write(self.args.isoexec, f"optimizer_step{self._successful_steps}.rank{dist.get_rank()}.json", {
            "rollout_id": self._rollout_id, "successful_steps": self._successful_steps,
            "grad_norm": float(grad_norm) if grad_norm is not None else None,
            "gradients": self._grad_receipt, "changed_parameters_local": len(changed),
            "changed_parameters_all_ranks": int(totals.item()), "changed_examples": changed[:8],
        })
        if int(totals.item()) == 0:
            raise RuntimeError("the optimizer step changed no parameter bytes on any rank")

    # -- rollout consumption ----------------------------------------------------------------------

    def train(self, rollout_id: int, rollout_data_ref, external_data=None):
        self._rollout_id = rollout_id
        return super().train(rollout_id, rollout_data_ref, external_data=external_data)

    def train_actor(self, rollout_id: int, rollout_data, external_data=None) -> None:
        limit = self.args.isoexec["max_optimizer_steps"]
        if limit is not None and self._successful_steps >= limit:
            # A probe rollout: the same independent forward and comparison, and no update.
            from slime.backends.megatron_utils.data import get_data_iterator

            self.compute_log_prob(get_data_iterator(rollout_data), rollout_data["num_microbatches"])
            return
        super().train_actor(rollout_id, rollout_data, external_data=external_data)
        if limit is not None and self._successful_steps > limit:
            raise RuntimeError(f"{self._successful_steps} optimizer steps ran; the configured limit is {limit}")

    def compute_log_prob(self, data_iterator, num_microbatches, store_prefix: str = "",
                         use_rollout_top_p_replay: bool = True):
        settings = self.args.isoexec
        if store_prefix or not settings["full_logprobs"]:
            return super().compute_log_prob(data_iterator, num_microbatches, store_prefix=store_prefix,
                                            use_rollout_top_p_replay=use_rollout_top_p_replay)
        from slime.backends.megatron_utils.loss import get_log_probs_and_entropy
        from slime.backends.megatron_utils.model import forward_only

        from .prescore import PrescorePass, compare_microbatch, finish_pass, row_identities

        iterator = data_iterator[0]
        data = iterator.rollout_data
        rows, samples = data.get("rollout_full_logprobs"), data["sample_indices"]
        if rows is None:
            raise RuntimeError("full comparison is on but the rollout carried no full logprob rows")
        state = PrescorePass(temperature=float(self.args.rollout_temperature), vocab=int(rows[0].shape[-1]),
                             flip_bit=settings["fault"] == "flip_full_logprob_bit")
        versions = data.get("weight_versions") or [[] for _ in samples]
        # Every rank states its DP owner's rows, including stages that never see logits.
        for index, sample in enumerate(samples):
            state.input_rows.extend(row_identities(data["tokens"][index].cpu(), data["response_lengths"][index],
                                                   sample))
            state.weight_versions.update(str(v) for v in versions[index])
            if {str(v) for v in versions[index]} != {str(self.weight_updater.weight_version)}:
                state.version_failures.append({"sample": sample, "versions": versions[index],
                                               "expected": str(self.weight_updater.weight_version)})

        def compare_then_score(logits, **kwargs):
            local = iterator.micro_batch_indices[iterator.offset - 1]
            compare_microbatch(
                state, logits, samples=[samples[i] for i in local], tokens=[data["tokens"][i] for i in local],
                total_lengths=kwargs["total_lengths"], response_lengths=kwargs["response_lengths"],
                engine_rows=[rows[i] for i in local], weight_versions=[[str(v) for v in versions[i]] for i in local],
            )
            return get_log_probs_and_entropy(logits, **kwargs)

        from slime.observability.timer import timer

        with timer("log_probs"):
            out = forward_only(compare_then_score, self.args, self.model, data_iterator, num_microbatches,
                               store_prefix="", use_rollout_top_p_replay=use_rollout_top_p_replay)
        receipt = finish_pass(state, step=0 if self._rollout_id is None else self._rollout_id)
        if dist.get_rank() == 0:
            _write(settings, f"full_logprob_rollout{self._rollout_id}.json", {
                "rollout_id": self._rollout_id, "successful_steps_before": self._successful_steps, **receipt,
            })
        return out

    # -- weight sync ------------------------------------------------------------------------------

    def update_weights(self) -> None:
        super().update_weights()
        self._syncs += 1
        settings = self.args.isoexec
        if dist.get_rank() != 0:
            return
        import ray

        from isoexec.runtimes.sglang.model import WEIGHT_RECEIPT_NAME

        metadata = self._weight_metadata
        payload = {
            "sync": self._syncs, "weight_version": str(self.weight_updater.weight_version),
            "successful_steps": self._successful_steps, "verify_weights": settings["verify_weights"],
            "source": {"parameters": len(metadata),
                       "bytes": sum(torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
                                    for _, dtype, shape in metadata)},
        }
        if settings["verify_weights"]:
            engines = ray.get(self.rollout_manager.get_updatable_engines_and_lock.remote())[0]
            answers = ray.get([engine.get_weights_by_name.remote(WEIGHT_RECEIPT_NAME, 1 << 24) for engine in engines])
            payload["engines"] = [engine_receipt(answer) for answer in answers if answer is not None]
            versions = ray.get([engine.get_weight_version.remote() for engine in engines])
            payload["engine_versions"] = [version for version in versions if version is not None]
        _write(settings, f"weights_sync{self._syncs}.json", payload)


def _gloo():
    from slime.utils.distributed_utils import get_gloo_group

    return get_gloo_group()


__all__ = ["GateStream", "IsoExecMegatronTrainRayActor", "engine_receipt"]
