"""Validation-only terminal W1 comparison around SkyRL's unchanged native loop.

The normal loop performs one real update and both native weight syncs. In a
colocated run, insert the final rollout just before its terminal engine sleep,
then score after that SAME sleep. Non-colocated runs score after the second sync.
No optimizer call, extra sync, fabricated training result or replacement loop.
"""

import copy
import json
import math
import time


def lifecycle_predicates(events):
    """Judge actual native call completions, independently of log banners."""
    names = [e.get("event") for e in events]
    expected = ["sync_complete", "comparison_complete", "optimizer_started", "optimizer_completed",
                "sync_complete", "comparison_complete", "training_complete"]
    syncs = [e for e in events if e.get("event") == "sync_complete"]
    comparisons = [e for e in events if e.get("event") == "comparison_complete"]
    updates = [e for e in events if e.get("event") == "optimizer_completed"]
    return {
        "single_update_call_order": names == expected,
        "single_update_sync_versions": [e.get("version_index") for e in syncs] == [0, 1],
        "single_update_compared_versions": [(e.get("version_index"), e.get("global_step")) for e in comparisons]
        == [(0, 1), (1, 2)] and all(type(e.get("verified_rows")) is int and e["verified_rows"] > 0 for e in comparisons),
        "single_update_completed_optimizer": len(updates) == 1 and all(
            e.get("model") == "policy" and isinstance(e.get("grad_norm"), (float, int))
            and math.isfinite(e["grad_norm"]) and e["grad_norm"] > 0 for e in updates
        ),
    }


class SingleUpdateValidation:
    def __init__(self, trainer, root, *, prepare=None):
        self.trainer, self.root = trainer, root
        self.prepare = prepare or self._prepare
        self.syncs = self.updates = self.comparisons = 0
        self.prompts = None
        self.originals = []

    def event(self, event, **fields):
        record = {"event": event, "global_step": int(self.trainer.global_step), **fields,
                  "wall_time": time.time()}
        with (self.root / "single-update-lifecycle.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, sort_keys=True) + "\n")

    def replace(self, owner, name, method):
        # Restore instance dictionaries exactly: inherited methods must not become
        # persistent instance overrides after this validation run.
        self.originals.append((owner, name, name in vars(owner), vars(owner).get(name)))
        setattr(owner, name, method)

    def restore(self):
        for owner, name, existed, value in reversed(self.originals):
            if existed:
                setattr(owner, name, value)
            else:
                delattr(owner, name)
        self.originals.clear()

    @staticmethod
    def _prepare(trainer, prompts):
        from skyrl.train.generators.utils import prepare_generator_input
        from skyrl.backends.skyrl_train.inference_servers.engine_utils import get_sampling_params_for_backend

        cfg = trainer.cfg
        return prepare_generator_input(
            prompts, cfg.generator.n_samples_per_prompt,
            get_sampling_params_for_backend(cfg.generator.inference_engine.backend, cfg.generator.sampling_params),
            cfg.environment.env_class, "train", trainer.global_step,
        )

    async def final_compare(self, sleep=None):
        if (self.syncs, self.updates, self.comparisons) != (2, 1, 1) or self.prompts is None:
            raise RuntimeError("terminal compare requires two completed syncs and one checked optimizer update")
        trainer = self.trainer
        prior_step, prior_metrics = trainer.global_step, dict(trainer.all_metrics)
        trainer.global_step = 2
        try:
            print("[ISOEXEC-VALIDATION] START terminal_compare global_step=2", flush=True)
            inputs, uids = self.prepare(trainer, copy.deepcopy(self.prompts))
            output = await trainer.generate(inputs)
            if sleep is not None:
                await sleep()
            output, uids = trainer.postprocess_generator_output(output, uids)
            batch = trainer.convert_to_training_input(output, uids)
            trainer.fwd_logprobs_values_reward(batch)
        finally:
            trainer.global_step = prior_step
            trainer.all_metrics.clear()
            trainer.all_metrics.update(prior_metrics)

    def install(self):
        trainer, cfg = self.trainer, self.trainer.cfg.trainer
        if (cfg.epochs != 1 or cfg.update_epochs_per_batch != 1 or trainer.total_training_steps != 1
                or len(trainer.train_dataloader) != 1 or trainer.has_critic
                or cfg.policy_mini_batch_size != cfg.train_batch_size or cfg.eval_interval > 0
                or cfg.fully_async.enabled or cfg.rollout_logprob_comparison != "full" or cfg.resume_mode is not None):
            raise ValueError("single-update validation requires one native batch/epoch/policy mini-batch, full mode, no critic/eval/async")
        if trainer.global_step != 0:
            raise ValueError("single-update validation must start at W0/global_step=0 without resume")
        self.root.mkdir(parents=True, exist_ok=True)
        if (self.root / "single-update-lifecycle.jsonl").exists():
            raise ValueError("single-update validation requires a fresh evidence path")
        trim, forward = trainer._remove_tail_data, trainer.fwd_logprobs_values_reward
        optimize, sync = trainer.dispatch.optim_step, trainer.dispatch.save_weights_for_sampler
        initialize, sleep, train = (
            trainer.init_weight_sync_state,
            trainer.inference_engine_client.sleep,
            trainer.train,
        )
        sleep_installed = False

        def capture_prompts(entries):
            selected = trim(entries)
            self.prompts = copy.deepcopy(selected)
            return selected

        def checked_forward(batch):
            expected = (1, 0, 0) if self.comparisons == 0 else (2, 1, 1)
            if ((self.syncs, self.updates, self.comparisons) != expected
                    or trainer.global_step != self.comparisons + 1):
                raise RuntimeError("full comparison reached the wrong weight/update phase")
            result = forward(batch)
            count = int(trainer.all_metrics["policy/full_logprobs_verified_rows"])
            if count <= 0:
                raise RuntimeError("full comparison produced no verified rows")
            self.event("comparison_complete", version_index=self.syncs - 1, verified_rows=count)
            self.comparisons += 1
            return result

        def checked_optimizer(model, *args, **kwargs):
            if model != "policy" or (self.syncs, self.updates, self.comparisons) != (1, 0, 1):
                raise RuntimeError("single-update validation refuses an unchecked or extra optimizer mutation")
            self.event("optimizer_started", model=model)
            result = optimize(model, *args, **kwargs)
            grad_norm = float(result)
            if not math.isfinite(grad_norm) or grad_norm <= 0:
                raise RuntimeError("native optimizer returned a nonfinite or zero gradient norm")
            self.updates += 1
            self.event("optimizer_completed", model=model, grad_norm=grad_norm)
            return result

        async def checked_sync(*args, **kwargs):
            if (self.syncs, self.updates, self.comparisons) not in ((0, 0, 0), (1, 1, 1)):
                raise RuntimeError("single-update validation refuses an extra or out-of-order weight sync")
            result = await sync(*args, **kwargs)
            self.event("sync_complete", version_index=self.syncs)
            self.syncs += 1
            if self.syncs == 2 and not trainer.colocate_all:
                await self.final_compare()
            return result

        async def terminal_sleep(*args, **kwargs):
            if self.syncs == 2 and self.comparisons == 1:
                if trainer.global_step != 2:
                    raise RuntimeError("terminal engine sleep did not follow the completed native training step")
                return await self.final_compare(lambda: sleep(*args, **kwargs))
            return await sleep(*args, **kwargs)

        def checked_initialize(*args, **kwargs):
            nonlocal sleep_installed
            # SkyRL serializes the inference client to policy actors inside
            # init_weight_sync_state. Mutating client.sleep before that point
            # makes the client carry this validation closure (and the trainer's
            # queues), which Ray correctly refuses to pickle. Install the
            # terminal seam only after the native serialization completed.
            result = initialize(*args, **kwargs)
            if trainer.colocate_all:
                if sleep_installed:
                    raise RuntimeError("single-update validation saw repeated weight-sync initialization")
                self.replace(trainer.inference_engine_client, "sleep", terminal_sleep)
                sleep_installed = True
            return result

        async def checked_train():
            try:
                result = await train()
                if (self.syncs, self.updates, self.comparisons) != (2, 1, 2):
                    raise RuntimeError("native training ended without the complete W0/update/W1 validation")
                self.event("training_complete")
                return result
            finally:
                self.restore()

        self.replace(trainer, "_remove_tail_data", capture_prompts)
        self.replace(trainer, "fwd_logprobs_values_reward", checked_forward)
        self.replace(trainer.dispatch, "optim_step", checked_optimizer)
        self.replace(trainer.dispatch, "save_weights_for_sampler", checked_sync)
        self.replace(trainer, "init_weight_sync_state", checked_initialize)
        self.replace(trainer, "train", checked_train)
        return self
