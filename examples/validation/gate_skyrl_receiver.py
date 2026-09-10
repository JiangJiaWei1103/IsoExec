"""Real CUDA IPC -> WorkerWrap RPC -> graph replay across the production sleep/wake order.

Negate the sender's head so a skipped update cannot pass, then restore it. Each cycle checks
all live destination bytes AFTER the KV wake, and engine logprobs against the changed eager model.
The engine runs in a separate process, so IPC reconstruction is exercised across process boundaries.
"""

import argparse
import json
import os
import pickle
from pathlib import Path


def live_digest(worker):
    from isoexec import api
    from isoexec.checks.weights import digest_of
    from isoexec.sync.native_weight_sync import (
        is_synced_buffer,
    )
    from isoexec.sync.weights import (
        DECLARED_SYNCED_BUFFERS,
    )

    model = worker.model_runner.model.core_model
    params = dict(model.named_parameters())
    items = [(name, params[name]) for name in api.names(model)]
    items.extend(
        (name, value)
        for name, value in model.named_buffers()
        if value is not None and is_synced_buffer(name, declared=DECLARED_SYNCED_BUFFERS)
    )
    return digest_of(items)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--sampling-temperature", type=float)
    ap.add_argument("--top-k", type=int, default=1)
    ap.add_argument("--sleep-level", type=int, choices=(1, 2), default=2)
    ap.add_argument("--transport", choices=("ipc", "nccl"), default="ipc")
    ap.add_argument("--engine-gpu", help="Physical engine GPU for the separate NCCL worker")
    args = ap.parse_args()
    if args.transport == "nccl" and (args.tp != 1 or args.engine_gpu is None):
        ap.error("NCCL lane needs --tp=1 and a separate --engine-gpu")
    out = Path(args.out).resolve()
    if out.is_relative_to("/home/ray/default"):
        ap.error("artifacts must be outside /home/ray/default")
    out.mkdir(parents=True, exist_ok=True)
    from isoexec.runtimes.eager.host import (
        apply_trainer_env,
    )

    apply_trainer_env(args.ckpt)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    # Gate-only callable RPC for a full post-wake readback between our own local processes.
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from dataclasses import replace

    import torch
    from gate_vllm_engine import canonical_prompts, engine_generate
    from torch.multiprocessing.reductions import reduce_tensor
    from vllm import LLM, SamplingParams

    VLLM_WORKER_EXTENSION_CLS = "isoexec.integrations.skyrl.vllm.WorkerExtension"
    from isoexec import api
    from isoexec.checks.weights import (
        WeightDigest,
        sentinels,
    )
    from isoexec.runtimes.parallel import trivial_placement
    from isoexec.runtimes.vllm.wrapper import (
        model_config_for,
    )
    from isoexec.schema.run import Axis

    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    cfg = model_config_for(args.ckpt)
    kwargs = dict(
        model=args.ckpt,
        tokenizer=args.ckpt,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",
        seed=42,
        gpu_memory_utilization=0.3,
        kv_cache_memory_bytes=512 << 20,
        max_model_len=512,
        max_num_batched_tokens=128,
        max_num_seqs=16,
        enable_sleep_mode=True,
        trust_remote_code=True,
        disable_log_stats=True,
        worker_extension_cls=VLLM_WORKER_EXTENSION_CLS,
        weight_transfer_config={"backend": args.transport},
        compilation_config={"cudagraph_num_of_warmups": 1},
    )
    if args.tp > 1:
        kwargs["distributed_executor_backend"] = "mp"
    from isoexec import IsoExecConfig

    options = IsoExecConfig(
        score_temperature=args.temperature,
        engine_tp=args.tp,
        cudagraph_mode="FULL_DECODE_ONLY",
        enable_chunked_prefill=True,
    )
    kwargs.update(
        api.register(
            "vllm",
            cfg=cfg,
            model=args.ckpt,
            isoexec_config=options,
            engine_kwargs=kwargs,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            cudagraph_mode="FULL_DECODE_ONLY",
        )
    )
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if args.engine_gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.engine_gpu
    llm = LLM(**kwargs)
    if visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_devices
    elif args.engine_gpu is not None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    rpc = llm.collective_rpc
    import torch.distributed as dist
    import megatron.core.parallel_state as mpu
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from types import SimpleNamespace
    from skyrl.train.config import SkyRLTrainConfig
    from isoexec.integrations.skyrl.config import resolve
    from isoexec.integrations.skyrl.megatron import build_module
    from isoexec.integrations.skyrl.scoring import _find_isoexec_stage
    from skyrl.backends.skyrl_train.workers.megatron.megatron_model_wrapper import MegatronModelWrapper

    trainer_cfg = SkyRLTrainConfig()
    trainer_cfg.trainer.enable_isoexec = True
    trainer_cfg.trainer.strategy = "megatron"
    trainer_cfg.trainer.policy.model.path = args.ckpt
    trainer_cfg.trainer.remove_microbatch_padding = True
    trainer_cfg.trainer.gradient_checkpointing = False
    trainer_cfg.trainer.algorithm.temperature = args.temperature
    trainer_cfg.generator.sampling_params.temperature = args.temperature
    trainer_cfg.trainer.policy.megatron_config.expert_tensor_parallel_size = 1
    trainer_cfg.generator.inference_engine.tensor_parallel_size = args.tp
    resolve(trainer_cfg)
    dist.init_process_group("nccl", rank=0, world_size=1, store=dist.HashStore())
    mpu.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
    )
    model_parallel_cuda_manual_seed(42)
    worker = SimpleNamespace(cfg=trainer_cfg.trainer, _isoexec_section_name="policy", _rank=0)
    modules = build_module(worker, wrap_with_ddp=False, ddp_config=None, lora_config=None, bf16=True)
    wrapper = MegatronModelWrapper(trainer_cfg.trainer, modules, None, is_vlm=False)
    stage = _find_isoexec_stage(modules)
    eager = stage.unified

    def trainer_score(model, full, order, device):
        result = {}
        for sid in order:
            tokens = torch.tensor([full[sid]], dtype=torch.long, device=device)
            batch = {
                "sequences": tokens,
                "attention_mask": torch.ones_like(tokens),
                "position_ids": torch.arange(tokens.shape[1], dtype=torch.long, device=device).unsqueeze(0),
                "num_actions": tokens.shape[1] - 1,
                "rollout_expert_indices": None,
                "router_padding_mask": None,
            }
            with torch.no_grad():
                scores = wrapper.forward(
                    [batch], seq_len=tokens.shape[1], micro_batch_size=1, temperature=args.temperature
                )
            result[sid] = scores[0].detach().cpu()
        return result

    prompts = canonical_prompts([17, 31, 65], cfg.vocab, 42)
    sp = SamplingParams(
        max_tokens=8,
        temperature=args.temperature if args.sampling_temperature is None else args.sampling_temperature,
        top_k=args.top_k,
        prompt_logprobs=1,
        logprobs=1,
        seed=42,
    )
    baseline = engine_generate(llm, prompts, list(prompts), sp)
    report = {
        "cycles": [],
        "baseline_ids": {str(sid): row["gen_ids"] for sid, row in baseline.items()},
        "engine_kwargs": {k: str(v) for k, v in kwargs.items()},
    }

    placements = [
        replace(trivial_placement(side="engine"), tp=Axis(args.tp, rank), etp=Axis(args.tp, rank))
        for rank in range(args.tp)
    ]

    if args.transport == "nccl":
        from concurrent.futures import ThreadPoolExecutor
        import socket
        from skyrl.backends.skyrl_train.weight_sync.nccl_trainer_send import (
            nccl_trainer_send_weights,
        )

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        from isoexec.integrations.skyrl.vllm import init_weight_transfer

        init_info = dict(master_address="127.0.0.1", master_port=port, rank_offset=1, world_size=2)
        report["nccl_init"] = init_info
        (out / "gate.json").write_text(json.dumps(report, indent=2) + "\n")
        transfer_pool = ThreadPoolExecutor(max_workers=1)
        future = transfer_pool.submit(rpc, "init_weight_transfer_engine", args=(init_info,))
        transfer_group = init_weight_transfer(init_info)
        future.result()

    def send(chunks):
        items = chunks[0]
        if args.transport == "nccl":
            update = dict(
                names=[n for n, _ in items],
                dtype_names=[str(t.dtype).removeprefix("torch.") for _, t in items],
                shapes=[list(t.shape) for _, t in items],
                packed=True,
            )
            future = transfer_pool.submit(rpc, "update_weights_nccl", args=(update,))
            nccl_trainer_send_weights(iter(items), transfer_group, packed=True)
            future.result()
            return
        dtype = items[0][1].dtype
        packed = []
        handles = {}
        for rank, chunk in enumerate(chunks):
            buffer = torch.empty(sum(t.numel() for _, t in chunk), dtype=dtype, device=torch.device("cuda", rank))
            offset = 0
            for (name, tensor), (expected_name, expected) in zip(chunk, items, strict=True):
                assert name == expected_name and tensor.dtype == dtype and tensor.shape == expected.shape
                buffer[offset : offset + tensor.numel()].copy_(tensor.detach().reshape(-1))
                offset += tensor.numel()
            packed.append(buffer)
            handles[str(torch.cuda.get_device_properties(rank).uuid)] = reduce_tensor(buffer)
            torch.cuda.synchronize(rank)
        import base64

        request = dict(
            names=[n for n, _ in items],
            dtype_names=[str(dtype).removeprefix("torch.")] * len(items),
            shapes=[list(t.shape) for _, t in items],
            sizes=[t.numel() for _, t in items],
            ipc_handles_pickled=base64.b64encode(pickle.dumps(handles)).decode(),
        )
        rpc("update_weights_ipc", args=(request,))
        del buffer, packed, request, handles
        torch.cuda.ipc_collect()

    try:
        head = eager.get_parameter("lm.head.weight")
        for step in (1, 2):
            with torch.no_grad():
                head.neg_()
            llm.sleep(level=args.sleep_level)
            llm.wake_up(tags=["weights"])
            rpc("skyrl_start_weight_update", args=(False,))
            from isoexec.checks.weights import SENTINEL_HANDSHAKE, encode_json

            header = encode_json(
                {"handshake": api.handshake(stage), "weight_version": f"receiver:{step}", "layout": "local"}, device=dev
            )
            send([[(SENTINEL_HANDSHAKE, header)] for _ in placements])
            digests = [WeightDigest() for _ in placements]
            chunks = [[] for _ in placements]
            size = 0
            streams = [api.weights(eager, dst=dst) for dst in placements]
            for row in zip(*streams, strict=True):
                _, tensor = row[0]
                if chunks[0] and (tensor.dtype != chunks[0][0][1].dtype or size + tensor.nbytes > 32 << 20):
                    send(chunks)
                    chunks, size = [[] for _ in placements], 0
                for digest, chunk, (name, value) in zip(digests, chunks, row, strict=True):
                    digest.update(name, value)
                    chunk.append((name, value))
                size += tensor.nbytes
            if chunks[0]:
                send(chunks)
            roots = [digest.hexdigest() for digest in digests]
            send([sentinels(f"receiver:{step}", root, device=dev) for root in roots])
            rpc("skyrl_finish_weight_update")
            api.record_weights(stage, digest=roots[0], version=f"receiver:{step}")
            llm.wake_up(tags=["kv_cache"])
            rpc("isoexec_verify_after_wake")
            actual = rpc(live_digest)
            assert actual == roots, ("post-wake applied bytes", actual, roots)
            generated = engine_generate(llm, prompts, list(prompts), sp)
            full = {sid: prompts[sid] + row["gen_ids"] for sid, row in generated.items()}
            scores = trainer_score(eager, full, list(prompts), dev)
            for sid, row in generated.items():
                n = len(prompts[sid])
                assert row["prompt_lp"] == scores[sid][: n - 1].tolist(), ("prompt", step, sid)
                assert row["gen_lp"] == scores[sid][n - 1 :].tolist(), ("decode", step, sid)
            changed = any(generated[s]["gen_ids"] != baseline[s]["gen_ids"] for s in prompts)
            assert changed == (step == 1), (
                "perturbation must change outputs; restore must recover them",
                step,
            )
            report["cycles"].append(
                {
                    "step": step,
                    "applied_tensors_per_rank": [digest.count for digest in digests],
                    "digests": roots,
                    "post_wake_all_bytes_match": True,
                    "logprob_max_diff": 0,
                    "changed_outputs": changed,
                }
            )
            (out / "gate.json").write_text(json.dumps(report, indent=2) + "\n")
        report["GATE"] = "PASS"
        print("RESULT production receiver PASS", flush=True)
    finally:
        (out / "gate.json").write_text(json.dumps(report, indent=2) + "\n")
        llm.llm_engine.engine_core.shutdown()
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
