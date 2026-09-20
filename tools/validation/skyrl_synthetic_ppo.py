"""Native BasePPOExp with a synthetic response-checksum reward for plumbing tests.

Validation-only hooks, driven by environment variables that production launches never set:

* ``ISOEXEC_VALIDATION_DUMP_DIR``: after every ``convert_to_training_input`` the driver appends
  its expected full-row keys for that batch to ``<dir>/data.jsonl`` (global step, global sample
  index, uid, real prompt/response tokens, loss mask, and per selected row the response index,
  token id and real-prefix digest computed exactly as the trainer rank computes it). Every entry
  into ``train_critic_and_policy`` is appended to ``<dir>/optimizer-calls.jsonl``.
* ``ISOEXEC_VALIDATION_INJECT_BITFLIP`` (``"<sample>:<response_index|auto>:<vocab|auto>"``):
  before the first converted batch is dispatched, flip the lowest bit of one NON-sampled engine
  vocabulary entry, record the exact location in ``<dir>/injection.json`` and let the production
  comparison decide. The expected outcome is a ``full_distribution.bits`` refusal before any
  optimizer step; the hook never touches the trainer's rows or the optimizer.
"""

import hashlib
import json
import os
import pathlib
import sys
import time

import ray


def main():
    from skyrl.train.config import SkyRLTrainConfig
    from skyrl.train.utils import validate_cfg
    from skyrl.train.utils.utils import initialize_ray

    cfg = SkyRLTrainConfig.from_cli_overrides(sys.argv[1:])
    validate_cfg(cfg)
    # Ray tasks do not inherit this process's environment; the validation switches are read here
    # and passed explicitly so a missing forward cannot silently disable them.
    hooks = {
        "dump_dir": os.environ.get("ISOEXEC_VALIDATION_DUMP_DIR"),
        "inject": os.environ.get("ISOEXEC_VALIDATION_INJECT_BITFLIP"),
        "single_update": os.environ.get("ISOEXEC_VALIDATION_SINGLE_UPDATE") == "1",
    }
    initialize_ray(cfg)
    if hooks["dump_dir"]:
        _dump_resolved_config(cfg, pathlib.Path(hooks["dump_dir"]))
    ray.get(run.remote(cfg, hooks))


def _expected_rows_for_batch(batch, uids, global_step):
    """The driver's view of the rows the trainer must verify, keyed like the trainer rank keys them."""
    from isoexec.integrations.skyrl.evidence import prefix_digest

    sequences = batch["sequences"]
    attention = batch["attention_mask"].bool()
    loss_mask = batch["loss_mask"]
    rollout_logprobs = batch.get("rollout_logprobs")
    sample_indices = batch.get("sample_indices")
    total_len = sequences.shape[1]
    response_length = loss_mask.shape[1]
    records = []
    for row in range(sequences.shape[0]):
        real = attention[row].nonzero(as_tuple=False).flatten()
        first_real = int(real[0].item()) if real.numel() else 0
        response_region = attention[row, total_len - response_length :]
        rows = []
        for col in range(response_length):
            if float(loss_mask[row, col]) <= 0:
                continue
            target = total_len - response_length + col
            prefix = sequences[row, first_real:target].tolist()
            rows.append(
                {
                    "response_token_index": col,
                    "token_id": int(sequences[row, target].item()),
                    "prefix_length": len(prefix),
                    "prefix_digest": prefix_digest(prefix),
                    "sampled_logprob": (float(rollout_logprobs[row, col]) if rollout_logprobs is not None else None),
                }
            )
        records.append(
            {
                "global_step": int(global_step),
                "sample_index": int(sample_indices[row].item()) if sample_indices is not None else row,
                "sample_index_scope": "global" if sample_indices is not None else "local",
                "uid": str(uids[row]),
                "real_length": int(attention[row].sum().item()),
                "response_token_ids": sequences[row, total_len - response_length :][response_region].tolist(),
                "loss_mask": [int(v) for v in loss_mask[row].tolist()],
                "expected_rows": rows,
            }
        )
    return records


def _inject_bitflip(path, batch, spec, global_step):
    """Flip one bit of a non-sampled engine entry in place; record and print where."""
    import torch

    rows = batch["rollout_full_logprobs"]
    loss_mask = batch["loss_mask"]
    sequences = batch["sequences"]
    parts = (spec or "").split(":")
    sample = int(parts[0]) if parts and parts[0] not in ("", "auto") else 0
    col_spec = parts[1] if len(parts) > 1 else "auto"
    vocab_spec = parts[2] if len(parts) > 2 else "auto"
    total_len, response_length, vocab_size = sequences.shape[1], loss_mask.shape[1], rows.shape[2]
    if col_spec == "auto":
        selected = (loss_mask[sample] > 0).nonzero(as_tuple=False).flatten()
        if selected.numel() == 0:
            raise RuntimeError("bit-flip injection: the chosen sample has no trainable response token")
        col = int(selected[0].item())
    else:
        col = int(col_spec)
    target = total_len - response_length + col
    sampled_token = int(sequences[sample, target].item())
    vocab = (sampled_token + 1) % vocab_size if vocab_spec == "auto" else int(vocab_spec)
    if vocab == sampled_token:
        raise RuntimeError("bit-flip injection must target a non-sampled vocabulary entry")
    bits = rows.view(torch.int32)
    before_u32 = int(bits[sample, col, vocab].item()) & 0xFFFFFFFF
    before_value = float(rows[sample, col, vocab].item())
    bits[sample, col, vocab] = bits[sample, col, vocab] ^ 1
    after_u32 = int(bits[sample, col, vocab].item()) & 0xFFFFFFFF
    after_value = float(rows[sample, col, vocab].item())
    record = {
        "hook": "convert_to_training_input (driver, after transport decode, before dispatch)",
        "global_step": int(global_step),
        "sample_index": sample,
        "response_token_index": col,
        "vocab_index": vocab,
        "sampled_token_id": sampled_token,
        "before_u32": before_u32,
        "after_u32": after_u32,
        "before_value": before_value,
        "after_value": after_value,
        "expected_refusal": (
            f"full_distribution.bits: row=<selected index of sample {sample}> token={vocab} "
            f"trainer=0x{before_u32:08x} engine=0x{after_u32:08x} mismatch_count=1"
        ),
        "wall_time": time.time(),
    }
    pathlib.Path(path).write_text(json.dumps(record, indent=2) + "\n")
    print(f"[ISOEXEC-VALIDATION] INJECT bit-flip {json.dumps(record, sort_keys=True)}", flush=True)


def _dump_resolved_config(cfg, root: pathlib.Path) -> None:
    """The validated configuration the driver will run, as plain JSON (evidence only)."""
    import dataclasses

    root.mkdir(parents=True, exist_ok=True)
    try:
        payload = dataclasses.asdict(cfg)
    except TypeError:
        payload = {"repr": repr(cfg)}
    (root / "resolved-config.json").write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


def _install_validation_hooks(hooks):
    dump_dir = (hooks or {}).get("dump_dir")
    inject = (hooks or {}).get("inject")
    if not dump_dir and not inject:
        return
    if not dump_dir:
        raise RuntimeError("ISOEXEC_VALIDATION_INJECT_BITFLIP requires ISOEXEC_VALIDATION_DUMP_DIR")
    from skyrl.train.trainer import RayPPOTrainer

    root = pathlib.Path(dump_dir)
    root.mkdir(parents=True, exist_ok=True)
    original_convert = RayPPOTrainer.convert_to_training_input
    original_train = RayPPOTrainer.train_critic_and_policy
    state = {"injected": False}

    def convert_to_training_input(self, generator_output, uids):
        batch = original_convert(self, generator_output, uids)
        if batch.get("rollout_full_logprobs") is not None:
            with (root / "data.jsonl").open("a", encoding="utf-8") as fh:
                for record in _expected_rows_for_batch(batch, uids, self.global_step):
                    fh.write(json.dumps(record, sort_keys=True) + "\n")
            if inject and not state["injected"]:
                _inject_bitflip(root / "injection.json", batch, inject, self.global_step)
                state["injected"] = True
        return batch

    def train_critic_and_policy(self, training_input):
        with (root / "optimizer-calls.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {"event": "train_critic_and_policy", "global_step": int(self.global_step), "wall_time": time.time()}
                )
                + "\n"
            )
        return original_train(self, training_input)

    RayPPOTrainer.convert_to_training_input = convert_to_training_input
    RayPPOTrainer.train_critic_and_policy = train_critic_and_policy
    print(f"[ISOEXEC-VALIDATION] hooks installed dump_dir={root} inject={inject!r}", flush=True)


@ray.remote(num_cpus=1)
def run(cfg, hooks=None):
    from skyrl.train.entrypoints.main_base import BasePPOExp
    from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput
    from skyrl_gym.envs.registration import register

    class ResponseChecksumEnv(BaseTextEnv):
        def __init__(self, env_config=None, extras=None):
            super().__init__()

        def step(self, action):
            # Continuous deterministic synthetic scores make distinct sampled
            # responses have distinct rewards, without changing PPO or logits.
            score = int.from_bytes(hashlib.sha256(action.encode()).digest()[:4], "big") / (2**32 - 1)
            return BaseTextEnvStepOutput(
                observations=[], reward=score, done=True, metadata={"synthetic_response_checksum": True}
            )

    register(id="isoexec_synthetic_checksum", entry_point=ResponseChecksumEnv)
    _install_validation_hooks(hooks)
    if (hooks or {}).get("single_update"):
        from tools.validation.single_update import SingleUpdateValidation

        class ValidationExp(BasePPOExp):
            def _setup_trainer(self):
                trainer = super()._setup_trainer()
                SingleUpdateValidation(trainer, pathlib.Path(hooks["dump_dir"])).install()
                return trainer

        ValidationExp(cfg).run()
    else:
        BasePPOExp(cfg).run()


if __name__ == "__main__":
    main()
