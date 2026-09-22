"""Teacher-forced vLLM replay against the recorded trainer checkpoint."""

from __future__ import annotations

import copy
import gc
import json
import os
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import torch

from isoexec.checks import Refusal

from .bundle import loaded_extension_receipt, sha256


def _extension_provenance_errors(receipt):
    provenance = receipt.get("extension_provenance", {})
    errors = [
        f"extension provenance unavailable: {item['path']} inode={item['inode']}: {item.get('error', '')}"
        for item in provenance.get("libraries", [])
        if item.get("status") != "verified"
    ]
    if provenance.get("complete") is False and not errors and not provenance.get("conflicting_paths"):
        errors.append("extension provenance is incomplete")
    errors.extend(f"conflicting mapped extension versions: {path}" for path in provenance.get("conflicting_paths", []))
    return errors


def _extension_digests(receipt):
    # Legacy receipts have only the path/digest dictionary. New receipts retain
    # every mapped inode, including multiple versions at one logical pathname.
    values = list(receipt.get("extensions", {}).items())
    values.extend(
        (item["path"], item["sha256"])
        for item in receipt.get("extension_provenance", {}).get("libraries", [])
        if item.get("status") == "verified"
    )
    return set(values)


def verify_receipts(manifest, *, force=False):
    from isoexec.ops._dispatch import resolved

    errors, checked = [], set()
    if manifest.get("extension_provenance_complete") is False:
        errors.append("bundle extension provenance is incomplete")
    for receipt in manifest.get("process_receipts", []):
        errors.extend(_extension_provenance_errors(receipt))
        implementations = receipt.get("arch_impls")
        if receipt.get("handshakes", {}).get("local") and implementations and implementations != resolved():
            errors.append(f"arch_impls: recorded={implementations}, current={resolved()}")
        for name, digest in _extension_digests(receipt):
            if (name, digest) in checked:
                continue
            checked.add((name, digest))
            try:
                actual = sha256(name)
            except OSError as exc:
                errors.append(f"extension {name}: {exc}")
                continue
            if actual != digest:
                errors.append(f"extension sha256 differs: {name}")
    if errors and not force:
        raise Refusal("replay receipt mismatch (override explicitly with --force): " + "; ".join(errors))
    return errors


def verify_loaded_extensions(manifest, *, force=False):
    recorded, errors = {}, []
    for receipt in manifest.get("process_receipts", []):
        errors.extend(_extension_provenance_errors(receipt))
        for path, digest in _extension_digests(receipt):
            recorded.setdefault(Path(path).name, set()).add(digest)
    current = loaded_extension_receipt()
    errors.extend(_extension_provenance_errors(current))
    for path, digest in _extension_digests(current):
        name = Path(path).name
        expected = recorded.get(name)
        jit = "site-packages" not in path and not path.startswith(("/usr/", "/lib/", "/lib64/"))
        if expected is not None and digest not in expected:
            errors.append(f"loaded extension sha256 differs: {path}")
        elif expected is None and jit:
            errors.append(f"loaded JIT extension absent from recorded receipts: {path}")
    if errors and not force:
        raise Refusal("replay loaded extension mismatch (override explicitly with --force): " + "; ".join(errors))
    return errors


def _verify_worker_extensions(worker, manifest, force):
    return verify_loaded_extensions(manifest, force=force)


def _verify_trace_geometry(worker, expected):
    from .capture import engine_config

    actual = engine_config(worker.model_runner)
    for key in ("block_size", "num_gpu_blocks", "mamba_cache_mode", "kv_cache_groups"):
        if actual[key] != expected[key]:
            raise Refusal(
                f"trace replay cache geometry differs at {key}: recorded={expected[key]} actual={actual[key]}"
            )


def classification(engine, trainer, recorded_engine, recorded_trainer, mask):
    mask = mask.bool()
    if not torch.equal(trainer[mask], recorded_trainer[mask]):
        return "trainer-not-reproduced"
    if torch.equal(engine[mask], recorded_engine[mask]):
        return "deterministic"
    if torch.equal(engine[mask], trainer[mask]):
        return "transient"
    return "different-divergence"


def sequence_data(batch, row):
    tokens = batch["sequences"][row]
    attention = batch["attention_mask"][row].bool()
    response = batch["response_mask"][row].bool()
    offset = int(
        batch.get("logprob_sequence_offset", batch.get("score_token_offset", tokens.numel() - response.numel()))
    )
    response_columns = response.nonzero().flatten()
    if not len(response_columns):
        raise Refusal(f"replay row {row} has no response tokens")
    first = offset + int(response_columns[0])
    last = offset + int(response_columns[-1]) + 1
    if last - first != len(response_columns):
        raise Refusal("replay requires contiguous response_mask")
    prompt = tokens[:first][attention[:first]].tolist()
    continuation = tokens[first:last].tolist()
    if not prompt:
        raise Refusal("replay needs a nonempty recorded prompt")
    return prompt, continuation, response_columns


def _trainer_scores(model, tokens, onset=None):
    from isoexec.common import make_sequence_context
    from isoexec.common.stack import positions_for_packed

    device = next(model.parameters()).device
    ids = torch.tensor(tokens, dtype=torch.long, device=device)
    cu = torch.tensor([0, len(tokens)], dtype=torch.int32, device=device)
    seq = make_sequence_context(positions_for_packed(model.positions_fn, ids, cu), cu, max_q=len(tokens))
    stages = {}
    if onset is not None:
        for i, layer in enumerate(model.lm.layers):

            def trace(name, value, i=i):
                stages[f"layer{i}.{name}"] = value[onset].detach().cpu().clone()

            layer.trace = trace
    with torch.no_grad():
        hidden = model.forward(model.embed_input_ids(ids), seq, aux={}).hidden
        if onset is not None:
            stages["final_norm"] = hidden[onset].detach().cpu().clone()
        scores = []
        # Bound the vocabulary logits allocation on a production checkpoint.
        for start in range(0, len(tokens) - 1, 128):
            stop = min(start + 128, len(tokens) - 1)
            logits = model.compute_logits(hidden[start:stop])
            if onset is not None and start <= onset < stop:
                stages["logits"] = logits[onset - start].detach().cpu().clone()
            scores.append(model.compute_logprobs(logits, ids[start + 1 : stop + 1], 1.0).cpu())
    for layer in model.lm.layers:
        layer.trace = None
    return torch.cat(scores), stages


def first_stage_difference(trainer, engine):
    if trainer.keys() != engine.keys():
        raise Refusal("bisect stage coverage differs between trainer and engine")
    for name in trainer:
        if trainer[name].shape != engine[name].shape:
            raise Refusal(
                f"bisect stage {name} shape differs: trainer={trainer[name].shape} engine={engine[name].shape}"
            )
        if not torch.equal(trainer[name], engine[name]):
            return {"stage": name, "max_abs_diff": float((trainer[name].float() - engine[name].float()).abs().max())}
    return None


def _restore_engine_weights(worker, paths):
    from .weights import resident_constants, resident_weights

    model = worker.model_runner.model
    tensors, _ = resident_weights(model.core_model)
    tensors.update(resident_constants(model.core_model))
    rank = worker.rank
    restored = []
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if int(payload["rank"]) != rank:
            continue
        if int(payload["tp"]) != model.placement.tp.size:
            raise Refusal("engine weight dump TP differs from replay TP")
        for name, recorded in payload["weights"].items():
            if name not in tensors:
                raise Refusal(f"engine dump has no resident replay tensor: {name}")
            target = tensors[name]
            if target.shape != recorded.shape or target.dtype != recorded.dtype:
                raise Refusal(f"engine weight dump shape/dtype differs: {name}")
            with torch.inference_mode():
                target.copy_(recorded.to(target.device))
            restored.append(name)
    return restored


class ForcedTokens:
    """Replace sampling only; vLLM still computes unmodified logprobs before sample()."""

    def __init__(self, sampler, request_tokens, request_ids, positions, stages=None, onset=None):
        self.sampler, self.original = sampler, sampler.sample
        self.tokens, self.request_ids, self.positions = request_tokens, request_ids, positions
        self.stages, self.onset = stages, onset
        self.recorded_stages = {}

    def __enter__(self):
        def sample(logits, metadata):
            ids = self.request_ids()
            if len(ids) != logits.shape[0]:
                raise Refusal("teacher forcing: sampler request rows disagree")
            forced = []
            for row, request_id in enumerate(ids):
                position = self.positions(request_id)
                tokens = self.tokens[request_id]
                if position >= len(tokens):
                    raise Refusal(f"teacher forcing exhausted recorded tokens for {request_id}")
                forced.append(tokens[position])
                target = self.onset.get(request_id) if isinstance(self.onset, dict) else self.onset
                if self.stages is not None and position == target:
                    captured = {name: value[row].detach().cpu().clone() for name, value in self.stages.items()}
                    if isinstance(self.onset, dict):
                        self.recorded_stages[request_id] = captured
                    else:
                        self.recorded_stages = captured
            return torch.tensor(forced, dtype=torch.long, device=logits.device), None

        self.sampler.sample = sample
        return self

    def __exit__(self, *args):
        self.sampler.sample = self.original


def _install_head_trace(worker, stages, enabled):
    model = worker.model_runner.model
    worker._isoexec_refusal_head = model.compute_logits if enabled else None
    if enabled:
        original = model.compute_logits

        def compute(hidden):
            stages["final_norm"] = hidden.detach().clone()
            logits = original(hidden)
            stages["logits"] = logits.detach().clone()
            return logits

        model.compute_logits = compute


def _install_forcing(worker, response, onset, bisect):
    runner = worker.model_runner
    stages, token_map = {}, {}
    if bisect:
        for index, layer in enumerate(runner.model.core_model.lm.layers):

            def capture(name, value, index=index):
                stages[f"layer{index}.{name}"] = value[-1:].detach().clone()

            layer.trace = capture

    def request_ids():
        ids = runner.input_batch.req_ids
        if len(ids) != 1:
            raise Refusal("standalone replay scheduled more than one request")
        token_map[ids[0]] = response
        return ids

    _install_head_trace(worker, stages, bisect)
    forcing = ForcedTokens(
        runner.sampler,
        token_map,
        request_ids,
        lambda request_id: len(runner.requests[request_id].output_token_ids),
        stages if bisect else None,
        onset,
    )
    forcing.__enter__()
    worker._isoexec_refusal_forcing = forcing


def _finish_forcing(worker):
    forcing = worker._isoexec_refusal_forcing
    forcing.__exit__()
    if worker._isoexec_refusal_head is not None:
        worker.model_runner.model.compute_logits = worker._isoexec_refusal_head
    del worker._isoexec_refusal_head
    for layer in worker.model_runner.model.core_model.lm.layers:
        layer.trace = None
    del worker._isoexec_refusal_forcing
    validation = getattr(worker, "_isoexec_refusal_trace_validation", None)
    if validation is not None:
        validation.__exit__()
        del worker._isoexec_refusal_trace_validation
    return forcing.recorded_stages


def run(
    bundle, *, repeat=200, engine_weights=False, bisect=False, with_trace=False, force=False, tp=None, kv_cache_mib=None
):
    if repeat < 1:
        raise ValueError("repeat must be positive")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise Refusal("replay requires explicit CUDA_VISIBLE_DEVICES")
    bundle = Path(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    receipt_errors = verify_receipts(manifest, force=force)
    if tp is None:
        engine_receipts = [
            r
            for r in manifest.get("process_receipts", [])
            if r.get("handshakes", {}).get("local", {}).get("topology", {}).get("host") == "vllm"
        ]
        if not engine_receipts:
            raise Refusal("bundle lacks engine TP placement; supply --tp explicitly")
        tp = int(engine_receipts[0]["handshakes"]["local"]["topology"]["tp"])
    if manifest["weights"]["status"] != "complete":
        raise Refusal("replay requires complete gate-time trainer weights; the base model is not a substitute")
    checkpoint = str(bundle / manifest["weights"]["path"])
    if not (Path(checkpoint) / "config.json").is_file():
        raise Refusal("gate-time export has no config.json")
    engine_configurations = [r["engine_config"] for r in manifest.get("process_receipts", []) if "engine_config" in r]
    engine_configuration = engine_configurations[0] if engine_configurations else {}
    if with_trace and not engine_configuration:
        raise Refusal("trace replay requires recorded engine cache geometry")
    batch = torch.load(bundle / "batch.pt", map_location="cpu", weights_only=False)
    index = json.loads((bundle / "divergence.json").read_text())
    if not index:
        raise Refusal("bundle contains no diverged sequences")
    from isoexec import api
    from isoexec.runtimes.eager.host import apply_trainer_env, install_trainer_kernels
    from isoexec.runtimes.parallel import trivial_placement

    for key, value in manifest.get("environment", {}).items():
        # Replay owns build paths: never overwrite the caller's private JIT build directories.
        if not key.endswith("_BUILD_DIR") and key != "ISOEXEC_REFUSAL_ROOT":
            os.environ[key] = value
    os.environ["ISOEXEC_MODEL_PATH"] = checkpoint
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    apply_trainer_env(checkpoint)
    from isoexec.runtimes.vllm.wrapper import model_config_for

    cfg = model_config_for(checkpoint)
    install_trainer_kernels(checkpoint)
    trainer = api.build(
        cfg, host="eager", placement=trivial_placement(side="trainer"), checkpoint=checkpoint, device="cuda"
    )
    receipt_errors.extend(verify_loaded_extensions(manifest, force=force))
    reference, trainer_stages = {}, {}
    records = {}
    for entry in index:
        row = entry["batch_idx"]
        prompt, response, columns = sequence_data(batch, row)
        onset = int(entry["onset_score_position"] - columns[0])
        scores, stages = _trainer_scores(trainer, prompt + response, len(prompt) + onset - 1 if bisect else None)
        reference[row] = scores[len(prompt) - 1 :]
        trainer_stages[row] = stages
        records[row] = (prompt, response, columns, onset)
    receipt_errors.extend(verify_loaded_extensions(manifest, force=force))
    del trainer
    # The handshake's process-model registry owns the last installed model.
    from isoexec.checks.handshake import _PROCESS_MODEL

    _PROCESS_MODEL.clear()
    gc.collect()
    torch.cuda.empty_cache()

    from vllm import LLM, SamplingParams

    max_length = max(len(p) + len(r) for p, r, _, _ in records.values())
    trace_records, trace_tokens = load_trace(bundle) if with_trace else ([], {})
    if with_trace:
        max_length = max(
            len(item["prompt_token_ids"]) + len(item["output_token_ids"]) for item in trace_tokens.values()
        )
        max_seqs = max(len(item["request_ids"]) for item in trace_records)
        max_tokens = max(item["scheduler_output"]["total_num_scheduled_tokens"] for item in trace_records)
    else:
        max_seqs, max_tokens = 1, max_length
    kwargs = {
        "model": checkpoint,
        "tokenizer": manifest.get("model_path", checkpoint),
        "skip_tokenizer_init": True,
        "tensor_parallel_size": tp,
        "dtype": "bfloat16",
        "max_model_len": max_length,
        "max_num_seqs": max_seqs,
        "max_num_batched_tokens": max_tokens,
        "enable_prefix_caching": False,
        "enable_chunked_prefill": True,
        "disable_log_stats": True,
    }
    if kv_cache_mib is not None or not with_trace:
        kwargs["kv_cache_memory_bytes"] = (kv_cache_mib or 1024) << 20
    if with_trace:
        blocks = []
        for item in trace_records:
            data = item["scheduler_output"]
            blocks.extend(v for new in data["scheduled_new_reqs"] for group in new["block_ids"] for v in group)
            blocks.extend(
                v
                for groups in data["scheduled_cached_reqs"]["new_block_ids"]
                if groups
                for group in groups
                for v in group
            )
        if max(blocks) >= engine_configuration["num_gpu_blocks"]:
            raise Refusal("recorded trace addresses blocks outside recorded cache capacity")
        kwargs.update(
            {
                key: engine_configuration[key]
                for key in ("block_size", "mamba_cache_mode", "max_model_len", "max_num_seqs", "max_num_batched_tokens")
            }
        )
        kwargs["num_gpu_blocks_override"] = engine_configuration["num_gpu_blocks"]
    if tp > 1:
        kwargs["distributed_executor_backend"] = "mp"
    graph_mode = "NONE" if bisect else engine_configuration.get("cudagraph_mode", "NONE").split(".")[-1]
    kwargs.update(
        api.register(
            "vllm",
            cfg=cfg,
            model=checkpoint,
            engine_kwargs=kwargs,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            cudagraph_mode=graph_mode,
        )
    )
    llm = LLM(**kwargs)
    from functools import partial

    for errors in llm.collective_rpc(partial(_verify_worker_extensions, manifest=manifest, force=force)):
        receipt_errors.extend(errors)
    if with_trace:
        llm.collective_rpc(partial(_verify_trace_geometry, expected=engine_configuration))
    if engine_weights:
        paths = sorted(str(p) for p in bundle.rglob("post-sync-weights.pt"))
        paths += sorted(str(p) for p in bundle.rglob("pre-sleep-weights.pt"))
        if not paths:
            raise Refusal("--engine-weights requested but bundle contains no engine weight dumps")
        from functools import partial

        restored = llm.collective_rpc(partial(_restore_engine_weights, paths=paths))
        if not any(restored):
            raise Refusal("engine weight dump did not restore any rank")
    counts, sequences = Counter(), []
    if with_trace:
        onsets = {row: record[3] for row, record in records.items()} if bisect else {}
        engine_runs = replay_trace(llm, bundle, batch, repeat=repeat, onsets=onsets)
    else:
        engine_runs = None
    for row, (prompt, response, columns, onset) in records.items():
        row_counts, bisection = Counter(), None
        for attempt in range(repeat):
            if with_trace:
                engine_scores = engine_runs[attempt]["scores"][row]
                stage_values = engine_runs[attempt]["stages"].get(row, {})
            else:
                from functools import partial

                llm.collective_rpc(partial(_install_forcing, response=response, onset=onset, bisect=bisect))
                try:
                    output = llm.generate(
                        [{"prompt_token_ids": prompt}],
                        SamplingParams(
                            max_tokens=len(response),
                            min_tokens=len(response),
                            temperature=0.0,
                            logprobs=1,
                            ignore_eos=True,
                        ),
                        use_tqdm=False,
                    )[0].outputs[0]
                finally:
                    rank_stages = llm.collective_rpc(_finish_forcing)
                if list(output.token_ids) != response:
                    raise Refusal("engine did not consume exactly the recorded tokens")
                engine_scores = torch.tensor(
                    [value[token].logprob for token, value in zip(response, output.logprobs, strict=True)]
                )
                stage_values = rank_stages[0]
            recorded_engine = batch["rollout_logprobs"][row, columns]
            recorded_trainer = batch["trainer_logprobs"][row, columns]
            mask = batch["loss_mask"][row, columns]
            verdict = classification(engine_scores, reference[row], recorded_engine, recorded_trainer, mask)
            row_counts[verdict] += 1
            counts[verdict] += 1
            if bisect:
                bisection = first_stage_difference(trainer_stages[row], stage_values)
        sequences.append(
            {"batch_idx": row, "uid": str(batch["uids"][row]), "counts": dict(row_counts), "bisect": bisection}
        )
    for errors in llm.collective_rpc(partial(_verify_worker_extensions, manifest=manifest, force=force)):
        receipt_errors.extend(errors)
    result = {
        "repeat": repeat,
        "counts": dict(counts),
        "sequences": sequences,
        "receipt_overrides": receipt_errors,
        "engine_weights": engine_weights,
        "cudagraph_mode": graph_mode,
        "bisect_forces_eager": bool(bisect),
        "with_trace": with_trace,
        "interpretation": "Clean replay and clean step weight hashes support a transient cause (race/hardware); consult the engine trace for lifecycle correlation, including preemption. Constant hashes establish local boundary consistency only; they do not establish trainer equality or verify KV/scratch state. A changed schedule or concurrency can hide a deterministic bug, so clean replay alone is not proof.",
    }
    (bundle / "replay-result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def scheduler_output(record):
    """Reconstruct the exact host schedule, including preemption and physical KV blocks."""
    import msgspec
    from vllm import SamplingParams
    from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput

    data = copy.deepcopy(record["scheduler_output"])
    fresh = []
    for item in data["scheduled_new_reqs"]:
        item = dict(item)
        if item["mm_features"] or item["lora_request"] is not None or item["prompt_embeds"] is not None:
            raise Refusal("trace replay needs token-only requests without LoRA or multimodal state")
        if item["sampling_params"] is not None:
            item["sampling_params"] = msgspec.convert(item["sampling_params"], type=SamplingParams)
            item["sampling_params"].logprobs = 1
        item["block_ids"] = tuple(item["block_ids"])
        fresh.append(NewRequestData(**item))
    data["scheduled_new_reqs"] = fresh
    cached = dict(data["scheduled_cached_reqs"])
    cached["resumed_req_ids"] = set(cached["resumed_req_ids"])
    cached["new_block_ids"] = [tuple(v) if v is not None else None for v in cached["new_block_ids"]]
    data["scheduled_cached_reqs"] = CachedRequestData(**cached)
    data["finished_req_ids"] = set(data["finished_req_ids"])
    if data["preempted_req_ids"] is not None:
        data["preempted_req_ids"] = set(data["preempted_req_ids"])
    if data["kv_connector_metadata"] is not None or data["ec_connector_metadata"] is not None:
        raise Refusal("trace contains external connector state absent from the bundle")
    return SchedulerOutput(**data)


class ReplayTraceValidation:
    """Check host state at the same preparation phase as the original scheduler trace."""

    def __init__(self, runner, records):
        self.runner, self.records, self.position = runner, records, 0
        self.prepare, self.update = runner._prepare_inputs, runner._update_states

    def check(self, scheduler_output):
        from .trace import request_state

        if self.position >= len(self.records):
            raise Refusal("trace replay prepared an unrecorded scheduler step")
        expected = self.records[self.position]
        actual = request_state(self.runner, scheduler_output)
        for key in ("request_ids", "num_computed_tokens", "gdn_slots", "gdn_rows"):
            if actual.get(key) != expected.get(key):
                raise Refusal(
                    f"trace replay scheduler step {self.position} {key} differs from recorded lifecycle: "
                    f"recorded={expected.get(key)!r}, replay={actual.get(key)!r}"
                )
        self.position += 1

    def __enter__(self):
        def prepare(*args, **kwargs):
            result = self.prepare(*args, **kwargs)
            self.check(args[0] if args else kwargs["scheduler_output"])
            return result

        def update(scheduler_output):
            result = self.update(scheduler_output)
            if not scheduler_output.total_num_scheduled_tokens:
                self.check(scheduler_output)
            return result

        self.runner._prepare_inputs, self.runner._update_states = prepare, update
        return self

    def __exit__(self, *args):
        self.runner._prepare_inputs, self.runner._update_states = self.prepare, self.update

    def complete(self):
        if self.position != len(self.records):
            raise Refusal(f"trace replay prepared {self.position} steps; recorded {len(self.records)}")


def _trace_validation_complete(worker):
    worker._isoexec_refusal_trace_validation.complete()


def _install_trace_forcing(worker, tokens, onsets, records):
    runner = worker.model_runner
    stages = {}
    if onsets:
        for index, layer in enumerate(runner.model.core_model.lm.layers):

            def capture(name, value, index=index):
                end_rows = runner.query_start_loc.cpu[1 : runner.input_batch.num_reqs + 1] - 1
                stages[f"layer{index}.{name}"] = value[end_rows.to(value.device)].detach().clone()

            layer.trace = capture
    _install_head_trace(worker, stages, bool(onsets))
    forcing = ForcedTokens(
        runner.sampler,
        tokens,
        lambda: runner.input_batch.req_ids,
        lambda request_id: len(runner.requests[request_id].output_token_ids),
        stages if onsets else None,
        onsets,
    )
    forcing.__enter__()
    worker._isoexec_refusal_forcing = forcing
    worker._isoexec_refusal_trace_validation = ReplayTraceValidation(runner, records)
    worker._isoexec_refusal_trace_validation.__enter__()


def trace_request_rows(batch, outputs):
    """Bind authoritative engine IDs to final rows by trajectory identity, never prompt text."""
    sessions = {}
    for row, session in enumerate(batch["request_sessions"]):
        if session is None:
            continue  # padding has no engine request
        session = str(session)
        if session in sessions:
            raise Refusal(f"trace replay has duplicate final-batch request session: {session}")
        sessions[session] = row
    mapping = {}
    for request_id, output in outputs.items():
        session = output.get("session_id")
        if session is None:
            raise Refusal(f"trace output lacks trajectory session: {request_id}")
        if str(session) in sessions:
            mapping[request_id] = sessions[str(session)]
    missing = set(sessions.values()) - set(mapping.values())
    if missing:
        raise Refusal(f"trace output lacks final-batch request rows: {sorted(missing)}")
    return mapping


def replay_trace(llm, bundle, batch, *, repeat, onsets):
    from functools import partial

    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import AsyncModelRunnerOutput

    records, all_outputs = load_trace(bundle)
    tokens = {request_id: value["output_token_ids"] for request_id, value in all_outputs.items()}
    mapping = trace_request_rows(batch, all_outputs)
    scheduled_ids = {key for record in records for key in record["scheduler_output"]["num_scheduled_tokens"]}
    if scheduled_ids - tokens.keys():
        raise Refusal("trace includes requests whose recorded continuation tokens are absent")
    request_onsets = {request_id: onsets[row] for request_id, row in mapping.items() if row in onsets}
    core = llm.llm_engine.engine_core.engine_core
    executor = core.model_executor
    results = []
    for _ in range(repeat):
        scores = {row: [] for row in mapping.values()}
        llm.collective_rpc(partial(_install_trace_forcing, tokens=tokens, onsets=request_onsets, records=records))
        try:
            for record in records:
                output = scheduler_output(record)
                result = executor.execute_model(output)
                if result is None:
                    result = executor.sample_tokens(None)
                if isinstance(result, AsyncModelRunnerOutput):
                    result = result.get_output()
                for request_id, sampled in zip(result.req_ids, result.sampled_token_ids, strict=True):
                    if request_id not in mapping or not sampled:
                        continue
                    row_index = result.req_id_to_index[request_id]
                    token_ids = result.logprobs.logprob_token_ids[row_index]
                    values = result.logprobs.logprobs[row_index]
                    match = (token_ids == sampled[0]).nonzero()[0]
                    if not len(match):
                        raise Refusal("trace replay omitted forced token logprob")
                    scores[mapping[request_id]].append(float(values[match[0]]))
            llm.collective_rpc(_trace_validation_complete)
        finally:
            rank_stages = llm.collective_rpc(_finish_forcing)
            cleanup = SchedulerOutput.make_empty()
            cleanup.finished_req_ids = scheduled_ids
            executor.execute_model(cleanup)
        for row, values in scores.items():
            if len(values) != len(sequence_data(batch, row)[1]):
                raise Refusal(
                    f"trace replay row {row} produced {len(values)} scores; recorded continuation length differs"
                )
        results.append(
            {
                "scores": {row: torch.tensor(values) for row, values in scores.items()},
                "stages": {mapping[request_id]: values for request_id, values in rank_stages[0].items()},
            }
        )
    return results


def load_trace(bundle):
    paths = sorted(bundle.rglob("trace.jsonl"))
    if not paths:
        raise Refusal("--with-trace requested but no scheduler trace was captured")
    records = [json.loads(line) for line in paths[0].read_text().splitlines()]
    if not records:
        raise Refusal("scheduler trace is empty")
    # A shared replay stream is valid only if every captured TP rank recorded
    # the same physical host layout. Refuse different rank-local histories.
    for path in paths[1:]:
        with path.open() as stream:
            for step, (expected, line) in enumerate(zip_longest(records, stream)):
                if expected is None or line is None:
                    raise Refusal(f"captured rank trace length differs: {path}")
                actual = json.loads(line)
                for key in ("scheduler_output", "request_ids", "num_computed_tokens", "gdn_slots", "gdn_rows"):
                    if actual.get(key) != expected.get(key):
                        raise Refusal(
                            f"captured rank traces differ at step {step} {key}; "
                            f"a shared replay schedule cannot reproduce rank-local lifecycle: {path}"
                        )
    outputs = {}
    for path in bundle.rglob("request-outputs.jsonl"):
        for line in path.read_text().splitlines():
            item = json.loads(line)
            request_id = item.get("request_id")
            if not isinstance(request_id, str) or not request_id:
                raise Refusal("trace output lacks an authoritative engine request ID")
            if request_id in outputs and outputs[request_id] != item:
                raise Refusal(f"conflicting captured outputs for engine request ID: {request_id}")
            outputs[request_id] = item
    if not outputs:
        raise Refusal("trace replay requires complete request-outputs.jsonl, including filtered trajectories")
    return records, outputs
