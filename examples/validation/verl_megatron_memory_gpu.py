"""Stress the real verl/IsoExec Megatron trainer at TP4/EP8, without rollout.

Use the production Python environment and external build-cache environment first.
Run on eight otherwise idle GPUs, writing receipts outside the source workspace::

    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --standalone --nproc-per-node=8 \
        examples/validation/verl_megatron_memory_gpu.py --config resolved-config.yaml \
        --out /mnt/local_store/memory-check --steps 2 --ballast-gib 6.5

Sequence limits and native minibatch counts come from the resolved production config.
For train128/mini32/n16 at DP2, each step has four minibatches of 256 microbatches
per rank. Explicit --microbatches/--minibatches overrides identify reduced tests.
The actual TrainingWorker iterator, outer train context, loss and optimizer are used.
Logical weights are exported and offloaded; no receiver or IPC transport is simulated.
Ballast represents retained rollout-engine memory, not its allocator fragmentation.
A CPU configuration/PPO-boundary check is available
with CUDA_VISIBLE_DEVICES='' and --cpu-check (without torchrun).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import os
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpu-check", action="store_true")
    p.add_argument("--ballast-gib", type=float, default=6.5)
    p.add_argument("--prompt-tokens", type=int, default=None)
    p.add_argument("--response-tokens", type=int, default=None)
    p.add_argument(
        "--microbatches",
        type=int,
        default=None,
        help="Explicit local microbatch-count override; default derives prompt minibatch * rollout.n / DP",
    )
    p.add_argument("--minibatches", type=int, default=None, help="Explicit minibatch-count override per outer step")
    p.add_argument(
        "--steps", type=int, default=2, help="Native outer training steps, including score/export/offload lifecycle"
    )
    p.add_argument("--export-weights", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--stop-allocated-gib", type=float, default=0.0, help="Optional synchronized diagnostic stop; zero disables"
    )
    p.add_argument("--memory-history", type=int, default=50000)
    p.add_argument("--inventory-interval", type=int, default=32)
    p.add_argument(
        "--optimizer-total-steps", type=int, default=1350, help="Actual production driver-derived scheduler length"
    )
    return p


class DiagnosticStop(RuntimeError):
    pass


def batch_plan(cfg, *, world_size=8, microbatches=None, minibatches=None):
    """Mirror V1's prompt-to-response minibatch expansion and native DP split."""
    actor, rollout = cfg.actor_rollout_ref.actor, cfg.actor_rollout_ref.rollout
    tp, pp, cp = (
        int(getattr(actor.megatron, name))
        for name in ("tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size")
    )
    require(
        world_size > 0 and tp * pp * cp > 0 and world_size % (tp * pp * cp) == 0,
        "world size must be divisible by TP * PP * CP",
    )
    dp = world_size // (tp * pp * cp)
    prompt_mini, prompt_batch, n = int(actor.ppo_mini_batch_size), int(cfg.data.train_batch_size), int(rollout.n)
    require(prompt_mini > 0 and prompt_batch > 0 and n > 0, "positive production batch counts required")
    require(prompt_batch % prompt_mini == 0, "training prompt batch must divide into complete PPO minibatches")
    global_mini = prompt_mini * n
    require(global_mini % dp == 0, "expanded response minibatch must divide across DP ranks")
    require(int(actor.ppo_micro_batch_size_per_gpu) == 1, "this harness requires microbatch size 1")
    native_local, native_minis = global_mini // dp, prompt_batch // prompt_mini
    local = native_local if microbatches is None else microbatches
    count = native_minis if minibatches is None else minibatches
    require(local > 0 and count > 0, "positive batch-count overrides required")
    epochs = int(actor.ppo_epochs)
    require(epochs > 0, "positive PPO epoch count required")
    return {
        "world_size": world_size,
        "dp_size": dp,
        "rollout_n": n,
        "production_prompt_minibatch": prompt_mini,
        "production_global_minibatch": global_mini,
        "production_local_minibatch": native_local,
        "production_minibatches_per_step": native_minis,
        "microbatches_per_minibatch_per_rank": local,
        "minibatches_per_epoch": count,
        "ppo_epochs": epochs,
        "optimizer_updates_per_step": count * epochs,
        "microbatches_per_step_per_rank": local * count * epochs,
        "test_global_minibatch": local * dp,
        "test_sequences_per_rank": local * count,
        "batch_counts_match_production": local == native_local and count == native_minis,
        "reduced_batch_test": local < native_local or count < native_minis,
        "overrides": {"microbatches": microbatches, "minibatches": minibatches},
    }


def resolve_arguments(args):
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(args.config)
    args.batch_plan = batch_plan(cfg, microbatches=args.microbatches, minibatches=args.minibatches)
    args.dp_size = args.batch_plan["dp_size"]
    args.microbatches = args.batch_plan["microbatches_per_minibatch_per_rank"]
    args.minibatches = args.batch_plan["minibatches_per_epoch"]
    for key in ("production_global_minibatch", "production_local_minibatch", "production_minibatches_per_step"):
        setattr(args, key, args.batch_plan[key])
    prompt_limit, response_limit = int(cfg.data.max_prompt_length), int(cfg.data.max_response_length)
    overrides = {"prompt_tokens": args.prompt_tokens, "response_tokens": args.response_tokens}
    if args.prompt_tokens is None:
        args.prompt_tokens = prompt_limit
    if args.response_tokens is None:
        args.response_tokens = response_limit
    args.sequence_plan = {
        "production_prompt_limit": prompt_limit,
        "production_response_limit": response_limit,
        "test_prompt_tokens": args.prompt_tokens,
        "test_response_tokens": args.response_tokens,
        "limits_match_production": args.prompt_tokens == prompt_limit and args.response_tokens == response_limit,
        "reduced_length_test": args.prompt_tokens < prompt_limit or args.response_tokens < response_limit,
        "overrides": overrides,
    }
    return args


def configs(args):
    from omegaconf import OmegaConf, open_dict
    from verl.utils.config import omega_conf_to_dataclass

    cfg = OmegaConf.load(args.config)
    from isoexec.integrations.verl.training import prepare

    prepare(cfg)
    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.actor_rollout_ref.model, resolve=True))
    with open_dict(model_cfg):
        model_cfg.load_tokenizer = False
    model = omega_conf_to_dataclass(model_cfg)
    actor = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
    actor.model_config = model
    engine = actor.engine
    engine.use_dynamic_bsz = actor.use_dynamic_bsz
    engine.micro_batch_size_per_gpu = actor.ppo_micro_batch_size_per_gpu
    engine.infer_micro_batch_size_per_gpu = cfg.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu
    engine.max_token_len_per_gpu = actor.ppo_max_token_len_per_gpu
    engine.infer_max_token_len_per_gpu = cfg.actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu
    engine.use_remove_padding = model.use_remove_padding
    engine.use_fused_kernels = model.use_fused_kernels
    actor.optim.total_training_steps = args.optimizer_total_steps
    require(
        (
            engine.tensor_model_parallel_size,
            engine.expert_model_parallel_size,
            engine.expert_tensor_parallel_size,
            engine.pipeline_model_parallel_size,
            engine.context_parallel_size,
        )
        == (4, 8, 1, 1, 1),
        "expected exact TP4/EP8/ETP1/PP1/CP1",
    )
    require(
        engine.micro_batch_size_per_gpu == engine.infer_micro_batch_size_per_gpu == 1,
        "expected training and scoring microbatch1",
    )
    require(engine.param_offload and engine.optimizer_offload, "expected parameter and optimizer offload")
    require(actor.optim.override_optimizer_config["optimizer_cpu_offload"], "expected native full CPU optimizer")
    require(
        actor.optim.override_optimizer_config["optimizer_offload_fraction"] == 1.0,
        "expected full optimizer CPU offload",
    )
    return cfg, model, actor


def native_training_worker(engine, model, actor, rank, loss_fn, *, device_name="cuda"):
    """Use native worker methods around the initialized engine, without Ray dispatch."""
    from verl.utils.profiler import DistProfiler
    from verl.workers.engine_workers import TrainingWorker

    worker = object.__new__(TrainingWorker)
    worker.engine = engine
    worker.engine_config = actor.engine
    worker.model_config = model
    worker.device_name = device_name
    worker.flops_counter = None
    worker.loss_fn = loss_fn
    worker.profiler = DistProfiler(rank=rank)
    worker.train_batch = inspect.unwrap(TrainingWorker.train_batch).__get__(worker, TrainingWorker)
    return worker


def batch(args, prompt, response, dp_rank=0, microbatches=1):
    import torch
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu

    gen = torch.Generator(device="cpu").manual_seed(42 + dp_rank * 100003 + prompt + response)
    sequences = [torch.randint(32, 100000, (prompt + response,), generator=gen) for _ in range(microbatches)]
    nested = lambda values: torch.nested.as_nested_tensor(values, layout=torch.jagged)
    data = TensorDict(
        {
            "input_ids": nested(sequences),
            "prompts": nested([seq[:prompt] for seq in sequences]),
            "responses": nested([seq[prompt:] for seq in sequences]),
            "position_ids": nested([torch.arange(prompt + response) for _ in sequences]),
            "response_mask": nested([torch.ones(response, dtype=torch.bool) for _ in sequences]),
            "loss_mask": nested([torch.ones(response, dtype=torch.bool) for _ in sequences]),
            "advantages": nested([torch.ones(response) for _ in sequences]),
            "old_log_probs": nested([torch.full((response,), -1.0) for _ in sequences]),
        },
        batch_size=[microbatches],
    )
    tu.assign_non_tensor(
        data,
        temperature=1.0,
        use_dynamic_bsz=False,
        micro_batch_size_per_gpu=1,
        use_remove_padding=True,
        use_fused_kernels=False,
        max_response_len=response,
        global_batch_size=args.dp_size * microbatches,
        global_token_num=[prompt + response] * microbatches,
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
    )
    return data


def cpu_check(args):
    import torch
    from verl.utils import tensordict_utils as tu
    from verl.workers.utils.losses import ppo_loss

    from isoexec.integrations.verl.scoring import packed_batch

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU check requires GPUs hidden")
    _cfg, model, actor = configs(args)
    sequences = args.microbatches * args.minibatches
    data = batch(args, args.prompt_tokens, args.response_tokens, microbatches=sequences)
    iterator = tu.make_iterator(
        data,
        mini_batch_size=args.microbatches,
        epochs=actor.ppo_epochs,
        seed=actor.data_loader_seed,
        dataloader_kwargs={"shuffle": actor.shuffle},
    )
    count = 0
    for minibatch in iterator:
        count += 1
        require(len(minibatch) == args.microbatches, "native iterator produced wrong local minibatch size")
        if count != 1:
            continue
        ids, offsets, _targets, _temperature = packed_batch(minibatch)
        require(
            ids.numel() == args.microbatches * (args.prompt_tokens + args.response_tokens), "wrong packed token count"
        )
        tu.assign_non_tensor(
            minibatch,
            dp_size=args.dp_size,
            global_batch_size=args.dp_size * args.microbatches,
            batch_num_tokens=args.dp_size * args.microbatches * args.response_tokens,
        )
        values = torch.full((ids.numel(),), -1.0, requires_grad=True)
        output = {"log_probs": torch.nested.nested_tensor_from_jagged(values, offsets)}
        loss, _ = ppo_loss(actor, output, minibatch)
        loss.backward()
        require(
            torch.isfinite(loss)
            and values.grad is not None
            and torch.isfinite(values.grad).all()
            and values.grad.count_nonzero() > 0,
            "invalid native PPO boundary gradient",
        )
        receipt = {
            "packed_tokens_per_minibatch": ids.numel(),
            "ppo_loss": float(loss.detach()),
            "gradient_nonzero_count": int(values.grad.count_nonzero()),
        }
    require(count == args.batch_plan["optimizer_updates_per_step"], "native iterator update count mismatch")
    require(not torch.cuda.is_initialized(), "CPU check initialized CUDA")
    return {
        "status": "PASS",
        "cuda_initialized": False,
        "batch_plan": args.batch_plan,
        "sequence_plan": args.sequence_plan,
        "response_tokens_per_rank": args.response_tokens * sequences,
        "native_iterator_minibatches": count,
        "model": model.local_path,
        "trainer_tp": 4,
        "trainer_ep": 8,
        "microbatch_size": 1,
        "optimizer_total_steps": args.optimizer_total_steps,
        **receipt,
    }


def gpu_run(a):
    from omegaconf import OmegaConf

    from isoexec.runtimes.environment import resolved_environment

    raw = OmegaConf.load(a.config)
    os.environ.update({k: str(v) for k, v in resolved_environment(raw.actor_rollout_ref.model.path).items()})
    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    require(int(os.environ["WORLD_SIZE"]) == 8, "requires eight ranks")
    torch.cuda.set_device(local)
    a.out.mkdir(parents=True, exist_ok=True)
    report = {
        "rank": rank,
        "status": "RUNNING",
        "phase": "startup",
        "microbatches_per_rank": a.microbatches,
        "minibatches": a.minibatches,
        "steps": a.steps,
        "batch_plan": a.batch_plan,
        "sequence_plan": a.sequence_plan,
        "prompt_tokens": a.prompt_tokens,
        "response_tokens": a.response_tokens,
        "export_weights": a.export_weights,
        "production_global_minibatch": a.production_global_minibatch,
        "production_local_minibatch": a.production_local_minibatch,
        "production_minibatches_per_step": a.production_minibatches_per_step,
        "ballast_gib": a.ballast_gib,
        "samples": [],
        "config_sha256": sha(a.config),
        "harness_source": {"path": str(Path(__file__).resolve()), "sha256": sha(__file__)},
        "limitations": [
            "Synthetic fixed-length tokens (configured limits unless explicitly overridden); no actual rollout allocator.",
            "Weight export is consumed/discarded; no receiver or IPC transport.",
            "Batch-count overrides are reported explicitly; reduced runs do not certify full production accumulation.",
        ],
        "instrumentation": "Forward-step allocator observations and optional synchronized diagnostic memory threshold; no numerical op patches.",
    }
    started = time.monotonic()

    def write():
        report["elapsed_seconds"] = time.monotonic() - started
        (a.out / f"rank{rank}.json").write_text(json.dumps(report, indent=2, default=str) + "\n")

    def storage_bytes(values):
        seen = {}

        def visit(x):
            if isinstance(x, torch.Tensor):
                s = x.untyped_storage()
                seen[(str(x.device), s.data_ptr())] = s.nbytes()
            elif isinstance(x, dict):
                for value in x.values():
                    visit(value)
            elif isinstance(x, (list, tuple, set)):
                for value in x:
                    visit(value)

        visit(values)
        return sum(seen.values())

    def memory(label, **details):
        from isoexec.ops.collectives.pik import gemm

        item = {
            "label": label,
            "seconds": time.monotonic() - started,
            "step": report.get("step"),
            "allocated": torch.cuda.memory_allocated(),
            "reserved": torch.cuda.memory_reserved(),
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": torch.cuda.max_memory_reserved(),
            "workspace_active": storage_bytes(getattr(gemm, "_WORKSPACE", {})),
            "workspace_retired": storage_bytes(getattr(gemm, "_WORKSPACE_RETIRED", [])),
            **details,
        }
        report["samples"].append(item)
        write()
        return item

    def inventory(label):
        # Metadata only: never copy device values or retain tensor references in the receipt.
        storages = {}
        shape_totals = {}
        for obj in gc.get_objects():
            try:
                if not isinstance(obj, torch.Tensor) or not obj.is_cuda:
                    continue
                storage = obj.untyped_storage()
                key = (str(obj.device), storage.data_ptr())
                if key in storages:
                    continue
                rec = {
                    "device": str(obj.device),
                    "pointer": storage.data_ptr(),
                    "bytes": storage.nbytes(),
                    "shape": list(obj.shape),
                    "dtype": str(obj.dtype),
                    "requires_grad": obj.requires_grad,
                    "grad_fn": type(obj.grad_fn).__name__ if obj.grad_fn is not None else None,
                }
                storages[key] = rec
                group = (tuple(rec["shape"]), rec["dtype"], rec["grad_fn"])
                entry = shape_totals.setdefault(
                    group,
                    {
                        "shape": rec["shape"],
                        "dtype": rec["dtype"],
                        "grad_fn": rec["grad_fn"],
                        "count": 0,
                        "bytes": 0,
                    },
                )
                entry["count"] += 1
                entry["bytes"] += rec["bytes"]
            except (RuntimeError, ReferenceError, NotImplementedError):
                continue
        result = {
            "label": label,
            "cuda_storage_bytes_seen": sum(x["bytes"] for x in storages.values()),
            "storage_count": len(storages),
            "largest_storages": sorted(storages.values(), key=lambda x: x["bytes"], reverse=True)[:80],
            "shape_groups": sorted(shape_totals.values(), key=lambda x: x["bytes"], reverse=True)[:100],
            "coverage": "Python-GC-visible CUDA tensors only; allocator snapshot also includes C++-owned allocations.",
        }
        (a.out / f"rank{rank}-{label}-tensors.json").write_text(json.dumps(result, indent=2) + "\n")

    try:
        from isoexec.runtimes.megatron.communicators import prepare_environment

        prepare_environment()
        dist.init_process_group(
            "cpu:gloo,cuda:nccl",
            timeout=timedelta(seconds=900),
            device_id=torch.device("cuda", local),
        )
        _cfg, model, actor = configs(a)
        from verl.workers import engine_workers

        from isoexec.integrations.verl import scoring
        from isoexec.integrations.verl.megatron import IsoExecMegatronEngine
        from isoexec.ops.collectives.pik import gemm
        from isoexec.runtimes.megatron import host

        report["sources"] = {
            name: {"path": str(module.__file__), "sha256": sha(module.__file__)}
            for name, module in [
                ("gemm", gemm),
                ("scoring", scoring),
                ("megatron", sys.modules[IsoExecMegatronEngine.__module__]),
                ("megatron_host", host),
                ("verl_worker", engine_workers),
            ]
        }
        report["phase"] = "initialize"
        write()
        engine = IsoExecMegatronEngine(model, actor.engine, actor.optim, actor.checkpoint)
        engine.initialize()
        memory("initialized")
        ballast = torch.empty(int(a.ballast_gib * 2**30), device="cuda", dtype=torch.uint8).zero_()
        memory("ballast_reserved")
        from megatron.core import parallel_state as mpu

        require(
            (
                mpu.get_tensor_model_parallel_world_size(),
                mpu.get_expert_model_parallel_world_size(),
                engine.get_data_parallel_size(),
            )
            == (4, 8, a.dp_size),
            "actual topology differs from resolved plan",
        )
        report["updates"] = []
        for step in range(a.steps):
            report["step"] = step
            if a.export_weights:
                report["phase"] = "full_weight_export"
                write()
                stream, _ = engine.get_per_tensor_param()
                count = 0
                byte_count = 0
                try:
                    for name, tensor in stream:
                        count += 1
                        byte_count += tensor.numel() * tensor.element_size()
                    del tensor
                finally:
                    stream.close()
                del stream
                engine.to("cpu", model=True, optimizer=False, grad=False)
                gc.collect()
                torch.cuda.empty_cache()
                memory("weight_export_offloaded", tensors=count, logical_bytes=byte_count)
            from verl.utils import tensordict_utils as tu
            from verl.workers.utils.losses import ppo_loss
            from verl.workers.utils.padding import no_padding_2_padding

            dp_rank = engine.get_data_parallel_rank()
            data = batch(
                a,
                a.prompt_tokens,
                a.response_tokens,
                dp_rank,
                microbatches=a.microbatches * a.minibatches,
            )
            report["phase"] = "old_logprob_scoring"
            write()
            tu.assign_non_tensor(data, calculate_entropy=True)
            with engine.eval_mode():
                scores = engine.infer_batch(data, loss_function=None)
                prior = no_padding_2_padding(scores["model_output"]["log_probs"], data.to("cuda")).detach().cpu()
                require(torch.isfinite(prior).all(), "nonfinite old scores")
                require(torch.isfinite(scores["model_output"]["entropy"].values()).all(), "nonfinite scoring entropy")
            data["old_log_probs"] = torch.nested.as_nested_tensor(list(prior.unbind()), layout=torch.jagged)
            report["old_score_sha256"] = hashlib.sha256(prior.contiguous().numpy().tobytes()).hexdigest()
            del scores, prior
            gc.collect()
            memory("old_scores_offloaded")
            calculate_entropy = actor.calculate_entropy or actor.entropy_coeff != 0.0
            tu.assign_non_tensor(
                data,
                calculate_entropy=calculate_entropy,
                global_batch_size=a.microbatches * a.dp_size,
                mini_batch_size=a.microbatches * a.dp_size,
                epochs=actor.ppo_epochs,
                seed=actor.data_loader_seed,
                dataloader_kwargs={"shuffle": actor.shuffle},
            )
            # Use native worker implementations. Only Ray dispatch decorators are bypassed;
            # the actual engine, minibatch iterator, contexts, loss and scheduler are unchanged.
            from verl.workers.engine_workers import TrainingWorker

            loss_calls = 0
            exact_tokens = 0

            def checked_loss(model_output, data, dp_group=None):
                nonlocal loss_calls, exact_tokens
                loss_calls += 1
                if loss_calls <= a.microbatches:
                    with torch.no_grad():
                        actual = no_padding_2_padding(model_output["log_probs"], data)
                        expected = data["old_log_probs"].to_padded_tensor(0.0)
                        require(
                            torch.equal(actual, expected),
                            f"old/training logprob mismatch in first minibatch micro{loss_calls}",
                        )
                        exact_tokens += actual.numel()
                return ppo_loss(actor, model_output, data, dp_group=dp_group)

            worker = native_training_worker(engine, model, actor, rank, checked_loss)
            observed_forward = engine.forward_step
            counter = 0
            threshold = torch.zeros((), dtype=torch.float32, device="cuda")

            def inspect_forward(*args, _threshold=threshold, _step=step, _forward=observed_forward, **kwargs):
                nonlocal counter
                counter += 1
                sample = memory("train_microbatch_entry", microbatch=counter)
                if a.stop_allocated_gib:
                    _threshold.fill_(sample["allocated"] / 2**30)
                    dist.all_reduce(_threshold, op=dist.ReduceOp.MAX)
                    if float(_threshold) >= a.stop_allocated_gib:
                        raise DiagnosticStop(
                            f"global allocated memory reached {float(_threshold):.3f} GiB at microbatch {counter}"
                        )
                if a.inventory_interval and counter % a.inventory_interval == 0:
                    inventory(f"step{_step}-micro{counter}")
                output = _forward(*args, **kwargs)
                memory("train_microbatch_forward_done", microbatch=counter)
                return output

            engine.forward_step = inspect_forward
            report["phase"] = "native_train_mini_batch"
            write()
            torch.cuda.reset_peak_memory_stats()
            if a.memory_history:
                torch.cuda.memory._record_memory_history(max_entries=a.memory_history)
            memory("before_native_training")
            inventory(f"step{step}-before-training")
            output = inspect.unwrap(TrainingWorker.train_mini_batch)(worker, data)
            memory("native_training_completed")
            if output is not None:
                report["metrics"] = tu.get(output, "metrics")
                norms = report["metrics"].get("grad_norm", [])
                require(
                    norms and all(float(x) > 0 and torch.isfinite(torch.as_tensor(x)) for x in norms),
                    "missing/nonfinite/nonpositive native gradnorm",
                )
            expected_calls = a.microbatches * a.minibatches * actor.ppo_epochs
            require(
                loss_calls == counter == expected_calls,
                f"expected {expected_calls} microbatches, got {counter}/{loss_calls}",
            )
            require(exact_tokens == a.microbatches * a.response_tokens, "first-minibatch score coverage incomplete")
            if output is not None:
                require(
                    len(norms) == a.minibatches * actor.ppo_epochs, "optimizer update count differs from native plan"
                )
            report["updates"].append(
                {
                    "step": step,
                    "first_minibatch_exact_response_tokens": exact_tokens,
                    "loss_calls": loss_calls,
                    "train_microbatches_observed": counter,
                    "metrics": report.pop("metrics", None),
                    "old_score_sha256": report.pop("old_score_sha256"),
                }
            )
            del data, output, worker, checked_loss, inspect_forward
            engine.forward_step = observed_forward
            gc.collect()
            write()
        report["status"] = "PASS"
        write()
        dist.barrier()
        del ballast
        dist.destroy_process_group()
        return 0
    except Exception as error:
        report["status"] = "DIAGNOSTIC_STOP" if isinstance(error, DiagnosticStop) else "FAIL"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        report["traceback"] = traceback.format_exc()
        try:
            memory("failure_boundary")
            inventory("failure")
            torch.cuda.memory._dump_snapshot(str(a.out / f"rank{rank}-allocator.pickle"))
        except Exception as inventory_error:  # noqa: BLE001 -- preserve the original failure if diagnostics fail
            report["inventory_error"] = str(inventory_error)
        write()
        raise


def main():
    args = resolve_arguments(parser().parse_args())
    args.out.mkdir(parents=True, exist_ok=True)
    require(
        args.prompt_tokens >= 1 and args.response_tokens >= 1 and args.microbatches >= 1 and args.steps >= 1,
        "positive lengths/counts required",
    )
    require(args.ballast_gib >= 0, "negative ballast not allowed")
    require(
        args.inventory_interval >= 0 and args.memory_history >= 0 and args.stop_allocated_gib >= 0,
        "diagnostic limits must be nonnegative",
    )
    if args.cpu_check:
        receipt = cpu_check(args)
        (args.out / "cpu-check.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt, indent=2))
        return 0
    return gpu_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
