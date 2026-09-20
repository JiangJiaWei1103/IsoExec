"""Actual optimizer dispatch count and terminal comparison ordering, without Ray/CUDA."""

import asyncio
import importlib.util
import json
import pathlib
import sys
from types import SimpleNamespace as NS

import pytest

SINGLE_UPDATE = pathlib.Path(__file__).resolve().parents[4] / "tools" / "validation" / "single_update.py"
SPEC = importlib.util.spec_from_file_location("isoexec_single_update_validation", SINGLE_UPDATE)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
SingleUpdateValidation = MODULE.SingleUpdateValidation
lifecycle_predicates = MODULE.lifecycle_predicates


class _Trainer:
    def __init__(self, colocate, *, fail_compare=0, fail_sync=0, extra_update=False, omit_sleep=False):
        self.colocate_all, self.global_step = colocate, 0
        self.total_training_steps, self.has_critic = 1, False
        self.cfg = NS(trainer=NS(epochs=1, update_epochs_per_batch=1, policy_mini_batch_size=1,
                                train_batch_size=1, eval_interval=-1, fully_async=NS(enabled=False),
                                rollout_logprob_comparison="full", resume_mode=None))
        self.train_dataloader, self.all_metrics = [[{"prompt": "one"}]], {}
        self.trace, self.weights, self.engine_weights, self.synced = [], 0, None, 0
        self.fail_compare, self.fail_sync = fail_compare, fail_sync
        self.extra_update, self.omit_sleep = extra_update, omit_sleep
        class _Client:
            def __init__(client, owner):
                client.owner = owner

            async def sleep(client):
                await client.owner.sleep()

        self.inference_engine_client = _Client(self)
        self.dispatch = NS(optim_step=self.optimize, save_weights_for_sampler=self.sync)

    def init_weight_sync_state(self):
        # The real method serializes this client to policy actors. An instance
        # override here would carry the validation closure into Ray.
        assert "sleep" not in vars(self.inference_engine_client)
        self.trace.append(("init_weight_sync_state",))

    def _remove_tail_data(self, entries):
        return entries

    async def generate(self, inputs):
        self.trace.append(("generate", self.global_step, self.engine_weights))
        return {"weight": self.engine_weights}

    async def sleep(self):
        self.trace.append(("sleep", self.global_step))

    async def sync(self):
        self.synced += 1
        if self.synced == self.fail_sync:
            raise RuntimeError("sync failure")
        self.engine_weights = self.weights
        self.trace.append(("sync", self.weights))

    def postprocess_generator_output(self, output, uids):
        return output, uids

    def convert_to_training_input(self, output, uids):
        return output

    def fwd_logprobs_values_reward(self, batch):
        assert batch["weight"] == self.weights
        if self.global_step == self.fail_compare:
            raise RuntimeError("real comparison failure")
        self.trace.append(("compare", self.global_step, self.weights))
        self.all_metrics["policy/full_logprobs_verified_rows"] = 10 + self.global_step
        return batch

    def optimize(self, model):
        self.trace.append(("optimizer", model))
        self.weights += 1
        return 0.5

    async def train(self):
        self.init_weight_sync_state()
        await self.dispatch.save_weights_for_sampler()
        self.global_step = 1
        self._remove_tail_data(self.train_dataloader[0])
        batch = await self.generate({})
        if self.colocate_all:
            await self.inference_engine_client.sleep()
        self.fwd_logprobs_values_reward(batch)
        self.dispatch.optim_step("policy")
        if self.extra_update:
            self.dispatch.optim_step("policy")
        await self.dispatch.save_weights_for_sampler()
        self.global_step += 1
        if self.colocate_all and not self.omit_sleep:
            await self.inference_engine_client.sleep()
        self.global_step -= 1
        self.trace.append(("native_cleanup",))
        return "native result"


def _install(trainer, root):
    return SingleUpdateValidation(trainer, root, prepare=lambda tr, prompts: ({}, ["one"])).install()


def _events(root):
    return [json.loads(line) for line in (root / "single-update-lifecycle.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("colocate", [False, True])
def test_one_real_update_two_compares_native_cleanup_and_exact_sleep_count(tmp_path, colocate):
    trainer = _Trainer(colocate)
    state = _install(trainer, tmp_path)
    assert asyncio.run(trainer.train()) == "native result"
    assert (state.syncs, state.updates, state.comparisons) == (2, 1, 2)
    assert trainer.weights == 1 and trainer.synced == 2
    assert trainer.trace[0] == ("init_weight_sync_state",)
    assert [e for e in trainer.trace if e[0] == "compare"] == [("compare", 1, 0), ("compare", 2, 1)]
    assert len([e for e in trainer.trace if e[0] == "sleep"]) == (2 if colocate else 0)
    assert trainer.trace[-1] == ("native_cleanup",)
    assert trainer.all_metrics == {"policy/full_logprobs_verified_rows": 11}
    assert "train" not in vars(trainer) and "sleep" not in vars(trainer.inference_engine_client)
    assert not state.originals
    assert all(lifecycle_predicates(_events(tmp_path)).values())


@pytest.mark.parametrize("colocate", [False, True])
@pytest.mark.parametrize("fail_compare", [1, 2])
def test_comparison_failure_propagates_without_next_optimizer(tmp_path, colocate, fail_compare):
    trainer = _Trainer(colocate, fail_compare=fail_compare)
    state = _install(trainer, tmp_path)
    with pytest.raises(RuntimeError, match="real comparison failure"):
        asyncio.run(trainer.train())
    assert trainer.weights == (0 if fail_compare == 1 else 1)
    assert not all(lifecycle_predicates(_events(tmp_path)).values())
    assert "train" not in vars(trainer) and not state.originals


@pytest.mark.parametrize("fail_sync", [1, 2])
def test_sync_failure_never_runs_the_next_comparison(tmp_path, fail_sync):
    trainer = _Trainer(True, fail_sync=fail_sync)
    _install(trainer, tmp_path)
    with pytest.raises(RuntimeError, match="sync failure"):
        asyncio.run(trainer.train())
    assert len([e for e in trainer.trace if e[0] == "compare"]) == fail_sync - 1


def test_second_optimizer_call_is_refused_before_mutation(tmp_path):
    trainer = _Trainer(True, extra_update=True)
    _install(trainer, tmp_path)
    with pytest.raises(RuntimeError, match="extra optimizer mutation"):
        asyncio.run(trainer.train())
    assert trainer.weights == 1


def test_missing_native_terminal_sleep_cannot_silently_skip_w1_compare(tmp_path):
    trainer = _Trainer(True, omit_sleep=True)
    _install(trainer, tmp_path)
    with pytest.raises(RuntimeError, match="without the complete"):
        asyncio.run(trainer.train())


def test_real_inference_client_stays_ray_serializable_until_native_initialization(tmp_path):
    client_module = pytest.importorskip(
        "skyrl.backends.skyrl_train.inference_servers.remote_inference_client"
    )
    cloudpickle = pytest.importorskip("ray.cloudpickle")
    trainer = _Trainer(True)
    trainer.inference_engine_client = client_module.RemoteInferenceClient(
        proxy_url="http://router", server_urls=["http://engine"], data_parallel_size=1
    )
    state = _install(trainer, tmp_path)
    try:
        assert "sleep" not in vars(trainer.inference_engine_client)
        cloudpickle.dumps(trainer.inference_engine_client)
    finally:
        state.restore()


@pytest.mark.parametrize("field,value", [("epochs", 2), ("update_epochs_per_batch", 2),
                                         ("policy_mini_batch_size", 2), ("resume_mode", "latest")])
def test_unbounded_or_resumed_training_refuses(tmp_path, field, value):
    trainer = _Trainer(True)
    setattr(trainer.cfg.trainer, field, value)
    with pytest.raises(ValueError):
        _install(trainer, tmp_path)


@pytest.mark.parametrize("damage", ["drop", "extra_sync", "extra_optimizer", "stale_version", "zero_rows", "nan_grad"])
def test_incomplete_lifecycle_evidence_does_not_pass(tmp_path, damage):
    trainer = _Trainer(True)
    _install(trainer, tmp_path)
    asyncio.run(trainer.train())
    events = _events(tmp_path)
    if damage == "drop":
        events.pop(5)
    elif damage == "extra_sync":
        events.insert(6, events[4].copy())
    elif damage == "extra_optimizer":
        events.insert(6, events[3].copy())
    elif damage == "stale_version":
        events[5]["version_index"] = 0
    elif damage == "zero_rows":
        events[5]["verified_rows"] = 0
    else:
        events[3]["grad_norm"] = float("nan")
    assert not all(lifecycle_predicates(events).values())
