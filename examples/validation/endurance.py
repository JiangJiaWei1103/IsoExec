"""RL endurance: an N-step synchronous RL loop on the IsoExec runtime hosts.

The product claim, exercised end to end and in one process:

    step k:  engine rolls out (sampling, per-token logprobs, PRE-truncation per A25)
          -> trainer re-scores those exact tokens through the contracted forward (`trainer_score`)
          -> ASSERT rollout_vs_trainer_logprob_abs_diff == 0 on every contract-covered token
          -> one real optimizer step on a masked token-logprob surrogate loss
          -> weight sync trainer -> engine through `sync/weights.py` (logical names,
             weight_version stamped, engine state pools flushed)
          -> repeat, so every later step scores against WEIGHTS THAT MOVED.

Zero is the only acceptable diff: this is the metric the whole design exists to make exactly zero
(`policy/rollout_train_logprobs_abs_diff_mean` in a production DAPO run).

Trainer side: the eager host (`runtimes/eager/host.py`) with grad + AdamW. It is bitwise-equal to the
Megatron host (Megatron gate (a)) and to the bridge-built oracle (Eager oracle gate), and it co-exists with vLLM in
one process, which mcore's global `parallel_state` does not. Engine side: the vLLM core_model host.

This is the in-process equivalent of `examples/isoexec/run_qwen35_dapo_isoexec.sh`; what remains to
wire the SkyRL workers to these hosts is listed in the M9 report.

    source /mnt/local_store/isoexec-bringup/env.sh
    CUDA_VISIBLE_DEVICES=3 $PY examples/validation/endurance.py \
        --ckpt /mnt/local_store/isoexec-fixtures/tiny_qwen35_moe \
        --out /mnt/local_store/isoexec-results/c3lite_moe --steps 5
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import traceback

from isoexec.common.stack import positions_for_packed

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _log(msg: str) -> None:
    print(f"[c3lite] {msg}", flush=True)


def np_nextafter(x: float) -> float:
    """The next float32 above ``x`` -- one ulp, the smallest perturbation that is not zero."""
    import numpy as np

    return float(np.nextafter(np.float32(x), np.float32("inf")))


def roll_targets(target, cu):
    """Next-token targets inside each packed sequence (the last row wraps; it is masked out)."""
    import torch

    cu = cu.to(torch.long)
    T = int(cu[-1])
    pos = torch.arange(T, device=target.device)
    seq_idx = torch.searchsorted(cu[1:], pos, right=True)
    off = pos - cu[seq_idx]
    lens = cu[1:] - cu[:-1]
    nxt = torch.remainder(off + 1, lens[seq_idx])
    return target[cu[seq_idx] + nxt]


def pack(full_by_sid, order, dev):
    import torch

    ids = torch.tensor([t for s in order for t in full_by_sid[s]], dtype=torch.long, device=dev)
    lens = [len(full_by_sid[s]) for s in order]
    cu = torch.tensor([0] + list(itertools.accumulate(lens)), dtype=torch.int32, device=dev)
    return ids, cu


def trainer_logprobs(model, full_by_sid, order, dev, *, grad: bool):
    """Score `order`'s sequences packed thd. Returns (lp [T], ids, cu) with lp[t] = logprob of the
    token that follows position t inside its own sequence."""
    import torch

    from isoexec.common import make_sequence_context

    ids, cu = pack(full_by_sid, order, dev)
    positions = positions_for_packed(model.positions_fn, ids, cu)
    seq = make_sequence_context(positions, cu, max_q=int((cu[1:] - cu[:-1]).max()))
    targets = roll_targets(ids, cu)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        h = model.embed_input_ids(ids)
        out = model.forward(h, seq, aux={})
        logits = model.compute_logits(out.hidden)
        lp = model.compute_logprobs(logits, targets, 1.0)
    return lp, ids, cu


def slice_by_sid(lp, cu, order):
    """{sid: lp rows of that sequence, minus its wrapping last row}."""
    cu_l = cu.tolist()
    return {s: lp[cu_l[k] : cu_l[k + 1] - 1] for k, s in enumerate(order)}


def engine_rollout(llm, prompts_by_sid, order, sp):
    """{sid: {"gen_ids", "gen_lp", "prompt_lp", "n"}} -- the engine's returned logprobs."""
    from vllm.inputs import TokensPrompt

    outs = llm.generate(
        [TokensPrompt(prompt_token_ids=prompts_by_sid[s]) for s in order],
        sampling_params=sp,
        use_tqdm=False,
    )
    got = {}
    for sid, o in zip(order, outs):
        prompt = prompts_by_sid[sid]
        pl = o.prompt_logprobs
        plp = []
        for i in range(1, len(prompt)):
            d = pl[i] if pl is not None and i < len(pl) else None
            if d is None or prompt[i] not in d:
                raise RuntimeError(f"seq{sid}: prompt_logprobs missing the actual token at {i}")
            plp.append(float(d[prompt[i]].logprob))
        comp = o.outputs[0]
        gen_ids = list(comp.token_ids)
        glp = []
        for j, tok in enumerate(gen_ids):
            d = comp.logprobs[j]
            if tok not in d:
                raise RuntimeError(f"seq{sid}: sampled logprobs missing the sampled token at step {j}")
            glp.append(float(d[tok].logprob))
        got[sid] = {"prompt_lp": plp, "gen_ids": gen_ids, "gen_lp": glp, "n": len(prompt)}
    return got


def compare_step(engine_runs, tr_by_sid, order):
    """Per-sequence prefill+decode comparison. Bitwise or it is a failure: no tolerance anywhere."""
    rows, worst, n_tok, n_bad = [], 0.0, 0, 0
    for s in order:
        v = engine_runs[s]
        tr = tr_by_sid[s].detach().float().cpu()
        n = v["n"]
        for label, eng, ref in (
            ("prefill", v["prompt_lp"], tr[: n - 1]),
            ("decode", v["gen_lp"], tr[n - 1 : n - 1 + len(v["gen_lp"])]),
        ):
            import torch

            e = torch.tensor(eng, dtype=torch.float32)
            r = ref.to(torch.float32)
            if e.numel() != r.numel():
                rows.append({"sid": s, "part": label, "ok": False, "why": f"len {e.numel()} vs {r.numel()}"})
                n_bad += 1
                continue
            d = float((e - r).abs().max()) if e.numel() else 0.0
            bad = int((e != r).sum())
            worst = max(worst, d)
            n_tok += int(e.numel())
            n_bad += bad
            rows.append(
                {"sid": s, "part": label, "tokens": int(e.numel()), "max_abs_diff": d, "n_diff": bad, "ok": bad == 0}
            )
    return {"rows": rows, "max_abs_diff": worst, "tokens": n_tok, "n_diff": n_bad, "ok": n_bad == 0}


def optimizer_step(model, opt, full_by_sid, order, dev):
    """One real step: masked next-token-logprob surrogate loss over the rolled-out sequences."""
    import torch

    lp, ids, cu = trainer_logprobs(model, full_by_sid, order, dev, grad=True)
    cu_l = cu.tolist()
    mask = torch.zeros_like(lp, dtype=torch.bool)
    for k in range(len(order)):  # drop each sequence's wrapping last row
        mask[cu_l[k] : cu_l[k + 1] - 1] = True
    loss = -(lp * mask).sum() / mask.sum()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    missing = sum(1 for p in trainable if p.grad is None)
    nonfinite = sum(1 for p in trainable if p.grad is not None and not torch.isfinite(p.grad).all())
    gnorm = float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in trainable if p.grad is not None)))
    opt.step()
    torch.cuda.synchronize()
    return {
        "loss": float(loss.detach()),
        "grad_norm": gnorm,
        "n_trainable": len(trainable),
        "missing_grad": missing,
        "nonfinite_grad": nonfinite,
        "mask_tokens": int(mask.sum()),
    }


def sync_to_engine(trainer, wrapper, *, weight_version: str, tamper_weights: bool = False):
    """Trainer -> engine over LOGICAL names, THROUGH CHECK 4, then flush engine state.

    The sender streams through ``digest_stream``: every tensor unchanged, then the two uint8
    sentinels. The receiver splits them off, re-hashes what arrived on whatever device it arrived on,
    and ``verify`` judges the digest, the count and the version BEFORE a parameter is written. This
    is the same code the Megatron sender and the vLLM/SGLang receivers run in production -- one
    implementation, so the three sides agree by construction rather than by three hashers happening
    to match.

    ``tamper_weights`` flips one bit in one tensor AFTER the digest was computed over it: the
    ``--tamper weights`` negative, and the only one that perturbs bytes rather than a declaration.
    """
    import torch

    from isoexec import api
    from isoexec.checks.weights import (
        digest_received,
        digest_stream,
        verify,
    )
    from isoexec.schema import PlacementSpec

    dst = api.destination(PlacementSpec(tp=1, ep=1, dp=1, leaves=8, leaf_dtype="bf16", side="engine", etp=1))
    receipt: dict = {}
    pairs = []
    with torch.no_grad():
        stream = api.weights(trainer, dst=dst, full_provider=lambda name, local, spec: local)
        for name, t in digest_stream(stream, weight_version=weight_version, receipt=receipt):
            pairs.append((name, t.detach().clone()))
    if tamper_weights:
        # One bit, in the middle of the payload, after the sender hashed it. Nothing else changes.
        idx = next(i for i, (n, t) in enumerate(pairs) if t.numel() > 8 and t.dtype.is_floating_point)
        name, t = pairs[idx]
        flipped = t.clone()
        flat = flipped.reshape(-1).view(torch.uint8)
        flat[0] = flat[0] ^ 1
        pairs[idx] = (name, flipped)
        _log(f"TAMPER weights: flipped one bit of {name!r} after the digest closed")
    # THE GATE, before any copy. `digest_received` re-hashes exactly what the receiver holds.
    received, version, digest_hex = digest_received(pairs)
    last = getattr(wrapper, "_isoexec_checks", None)
    verify(received, digest=digest_hex, version=version, last_version=(last.weight_version if last else None))
    api.record_weights(trainer, digest=receipt["digest"], version=receipt["weight_version"])
    if last is not None:
        api.record_weights(wrapper, digest=digest_hex, version=version)
    payload = [(n, t) for n, t in pairs if not n.startswith("__isoexec__/")]
    loaded = wrapper.load_weights(iter(payload))
    n_loaded = len(loaded) if hasattr(loaded, "__len__") else 0
    stamped = False
    for attr in ("set_weight_version", "on_weight_sync"):
        fn = getattr(wrapper, attr, None)
        if callable(fn):
            try:
                fn(weight_version)
                stamped = True
                break
            except TypeError:
                fn()
                stamped = True
                break
    # Linear-attention state pools carry per-request recurrent state derived from the OLD weights;
    # a rollout that resumed one across an update would be scoring a different model (A32).
    flushed = 0
    try:
        from isoexec.ops.gdn.gdn_sm90.gdn_cpr_state import CPR_LAYERS

        for ly in CPR_LAYERS:
            for buf in ("ssm_state", "conv_state"):
                t = getattr(ly, buf, None)
                if t is not None:
                    t.zero_()
                    flushed += 1
    except Exception:  # noqa: BLE001 -- absence of the pool is not a sync failure
        pass
    return {
        "emitted": len(payload),
        "loaded": n_loaded,
        "weight_version": weight_version,
        "weights_digest": digest_hex,
        "version_stamped": stamped,
        "state_buffers_zeroed": flushed,
    }


def params_digest(model):
    """The model's weights as CHECK 4 hashes them -- the same rolling digest the sync verifies with.

    It used to be an fp32 CPU sha256 over ``.numpy().tobytes()``: a second hasher over the same
    bytes, several seconds per step, whose agreement with the sync's digest nothing asserted. This
    is the sync's own function on the model's own tensors, so "the weights moved" and "the sync
    carried them" are now the same measurement.
    """
    import torch

    from isoexec.checks.weights import digest_of

    with torch.no_grad():
        return digest_of((n, p.detach()) for n, p in sorted(model.named_parameters()))[:16]


#: The seven negatives, and which check each must be refused by. One perturbation, one side, one
#: field: the point is that the refusal reaches the RUN's exit code through the live path, not that
#: the comparison function works (``checks/tests`` owns that).
TAMPERS = ("config", "execution", "toolchain", "weights", "logprob", "engagement", "topology")


def apply_tamper(kind: str, trainer, wrapper) -> str:
    """Perturb ONE input on ONE side. Returns the refusal field the run must then name.

    Two of the seven perturb an input and RAISE HERE, because the check that owns them runs at
    install and not at the handshake: check 7 admits each side's OWN topology locally (a trainer at
    TP=4 and an engine at TP=8 are a legitimate pair, so the handshake deliberately does not compare
    them), and check 6 reads live counters. The rest perturb the ENGINE's attached state, which is
    what the engine tells the trainer about itself.

    Perturbing the state rather than rebuilding the engine with a different config is deliberate and
    it is not a weaker test of this file: the derivations are covered by the CPU negatives, and what
    a GPU run has to prove is that a disagreement reaches an EXIT CODE instead of a log line.
    """
    from isoexec.checks import engagement as eng
    from isoexec.checks.handshake import state_of
    from isoexec.checks.topology import check_topology

    state = state_of(wrapper)
    if kind == "config":
        state.config = "0" * 64
        return "digests.config"
    if kind == "execution":
        state.execution = "0" * 64
        return "digests.execution"
    if kind == "toolchain":
        switches = dict(state.toolchain["engine_switches"])
        switches["ISOEXEC_PIK_LEAVES"] = "3"
        state.toolchain = {**state.toolchain, "engine_switches": switches}
        return "toolchain.engine_switches.ISOEXEC_PIK_LEAVES"
    if kind == "topology":
        # An unproven TP, judged the way the host judges it at the end of install. Raises here.
        check_topology(state.topology._replace(tp=3))
        raise AssertionError("check_topology admitted tp=3")
    if kind == "engagement":
        # FREEZE one kernel's census at its install count: the shape of a bound impl that declines
        # every call. `rowinv` is the right one to freeze -- it is the binding the whole logprob
        # claim rests on, and it is on both sides.
        key = ("logprobs.log_softmax", "sm90_online_leaf8_v1")
        frozen = dict(eng.CENSUS[key]())
        eng.CENSUS = {**eng.CENSUS, key: lambda frozen=frozen: dict(frozen)}
        return "engagement.logprobs.log_softmax:sm90_online_leaf8_v1"
    if kind in ("weights", "logprob"):
        return {"weights": "digests.weights", "logprob": "scoring"}[kind]
    raise SystemExit(f"unknown --tamper {kind!r}; one of {list(TAMPERS)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--prompt-len", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument(
        "--optimizer",
        choices=("adamw", "sgd"),
        default="adamw",
        help="sgd carries no optimizer state: the only choice that fits a 9B trainer and a vLLM engine on one 80GB GPU",
    )
    ap.add_argument(
        "--train-suffix",
        default="",
        help="train only parameters whose logical name contains this substring (memory; '' = all)",
    )
    ap.add_argument("--seed", type=int, default=20260903)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.10)
    ap.add_argument("--kv-cache-memory-mib", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=256)
    ap.add_argument(
        "--tamper",
        choices=TAMPERS,
        default=None,
        help="perturb one input on one side; the run must EXIT with that check's Refusal (exit 3)",
    )
    args = ap.parse_args()
    if os.path.abspath(args.out).startswith("/home/ray/default"):
        print("REFUSAL: artifacts must not be written under /home/ray/default", file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)

    from isoexec.runtimes.eager.host import apply_trainer_env

    applied = apply_trainer_env(args.ckpt)
    os.environ["ISOEXEC_ISOEXEC"] = "1"
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    import torch

    if not torch.cuda.is_available():
        print("REFUSAL: needs a GPU", file=sys.stderr)
        return 2
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    report = {
        "ckpt": args.ckpt,
        "args": vars(args),
        "env": {k: v for k, v in applied.items() if "GDN" in k or "MM_" in k},
    }

    from isoexec import api
    from isoexec.runtimes.vllm.wrapper import (
        find_inprocess_model,
        model_config_for,
    )

    cfg = model_config_for(args.ckpt)
    vocab = cfg.vocab
    g = torch.Generator().manual_seed(args.seed)
    prompts = {s: torch.randint(0, vocab, (args.prompt_len,), generator=g).tolist() for s in range(args.prompts)}
    order = list(range(args.prompts))

    kwargs = dict(
        model=args.ckpt,
        tokenizer=args.ckpt,
        tensor_parallel_size=1,
        dtype="bfloat16",
        seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_model_len,
        max_num_seqs=max(8, args.prompts),
        trust_remote_code=True,
        disable_log_stats=True,
    )
    if args.kv_cache_memory_mib > 0:
        kwargs["kv_cache_memory_bytes"] = args.kv_cache_memory_mib << 20
    kwargs.update(
        api.register(
            "vllm", cfg=cfg, model=args.ckpt, engine_kwargs=kwargs, enable_chunked_prefill=False, cudagraph_mode="NONE"
        )
    )
    t0 = time.time()
    try:
        from vllm import LLM, SamplingParams

        llm = LLM(**kwargs)
    except Exception as e:  # noqa: BLE001 -- the refusal IS the result
        report["engine_start"] = {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-3000:],
        }
        _log(f"vLLM REFUSED to start: {type(e).__name__}: {e}")
        with open(os.path.join(args.out, "endurance.json"), "w") as fh:
            json.dump(report, fh, indent=1, default=str)
        return 4
    wrapper = find_inprocess_model(llm)
    if wrapper is None:
        report["engine_start"] = {
            "ok": False,
            "error": "engine model is not in this process (mp executor); the loop needs in-process weight sync",
        }
        with open(os.path.join(args.out, "endurance.json"), "w") as fh:
            json.dump(report, fh, indent=1, default=str)
        return 4
    report["engine_start"] = {"ok": True, "wall_s": round(time.time() - t0, 1)}
    _log(f"engine up in {time.time() - t0:.1f}s")

    from isoexec import api
    from isoexec.runtimes.eager.host import (
        install_trainer_kernels,
    )
    from isoexec.runtimes.parallel import trivial_placement

    install_trainer_kernels(args.ckpt)
    weights_path = os.path.join(args.ckpt, "model.safetensors")
    if not os.path.exists(weights_path):
        weights_path = args.ckpt
    t1 = time.time()
    trainer = api.build(
        cfg, host="eager", placement=trivial_placement(side="trainer"), checkpoint=weights_path, device=dev
    )
    for n, p in trainer.named_parameters():
        # v1: MTP rows are not in the forward, so they must not be trainable (A42 participation).
        train_it = (not n.startswith("mtp.")) and (args.train_suffix in n if args.train_suffix else True)
        p.requires_grad_(train_it)
    trainable = [p for p in trainer.parameters() if p.requires_grad]
    opt = (
        torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
        if args.optimizer == "adamw"
        else torch.optim.SGD(trainable, lr=args.lr, momentum=0.0)
    )
    report["trainable_params"] = len(trainable)
    _log(f"trainer (shard() TP=1, grad) built in {time.time() - t1:.1f}s")
    report["trainer_load"] = getattr(trainer, "shard_report", None)

    # ---------------- THE CHECKS ----------------
    # Both models are installed; `compare` runs checks 1, 2, 3 and the weight-version half of 4 in
    # both directions and returns the receipt. Every one of them is HARD -- there is no strict flag,
    # no demotion and no artifact to read -- so a disagreement stops the run here, before a single
    # token is generated, rather than being logged beside a green bitwise verdict.
    from isoexec.checks import Refusal
    from isoexec.checks.handshake import (
        check_engagement as checks_engagement,
    )
    from isoexec.checks.handshake import compare, handshake
    from isoexec.checks.logprob import (
        CONTRACTED,
        check_logprob_gate,
    )

    expected_field = {
        "config": "digests.config",
        "execution": "digests.execution",
        "toolchain": "toolchain.engine_switches.ISOEXEC_PIK_LEAVES",
        "topology": "topology",
        "engagement": "engagement.logprobs.log_softmax:sm90_online_leaf8_v1",
        "weights": "digests.weights",
        "logprob": "scoring",
    }.get(args.tamper)
    if expected_field:
        report["tamper"] = {"kind": args.tamper, "expected_field": expected_field}

    def _refused(where: str, exc: BaseException) -> int:
        """A Refusal is this run's RESULT when --tamper asked for one, and its failure otherwise."""
        report["RESULT"] = "REFUSED"
        report["refusal"] = {"where": where, "field": str(exc).split(":")[0], "message": str(exc)}
        _log(f"REFUSED at {where}: {exc}")
        with open(os.path.join(args.out, "endurance.json"), "w") as fh:
            json.dump(report, fh, indent=1, default=str)
        if expected_field and str(exc).startswith(expected_field):
            _log(f"RESULT: TAMPER-REFUSED as expected ({args.tamper} -> {expected_field})")
            return 3
        _log(f"RESULT: FAIL (unexpected refusal; expected {expected_field!r})")
        return 1

    try:
        if args.tamper:
            apply_tamper(args.tamper, trainer, wrapper)
        report["checks"] = compare(wrapper, trainer)
    except Refusal as e:
        return _refused("tamper" if args.tamper else "handshake", e)
    _log(f"checks: {json.dumps(report['checks']['digests'])} topology={report['checks']['topology']}")
    with open(os.path.join(args.out, "handshake.json"), "w") as fh:
        json.dump({"engine": handshake(wrapper), "trainer": handshake(trainer)}, fh, indent=1, default=str)

    sp = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=1.0,
        top_k=-1,
        prompt_logprobs=1,
        logprobs=1,
        seed=args.seed,
    )
    steps = []
    all_zero = True
    run_id = f"c3lite-{os.getpid()}"
    for k in range(args.steps):
        ts = time.time()
        try:
            runs = engine_rollout(llm, prompts, order, sp)
        except Refusal as e:
            # The engine's OWN check-6 latch fires inside `generate` on its second real batch, so a
            # frozen census refuses there rather than at this file's own call below.
            return _refused(f"engine rollout (step {k})", e)
        t_gen = time.time() - ts
        full = {s: prompts[s] + runs[s]["gen_ids"] for s in order}
        lp, _, cu = trainer_logprobs(trainer, full, order, dev, grad=False)
        torch.cuda.synchronize()
        if args.tamper == "logprob" and k == 0:
            # One ulp of one token, on the ENGINE's number, after both sides computed it. Check 5's
            # bound is 0.0, so one ulp is a refusal -- which is the whole claim, stated as a test.
            first = order[0]
            runs[first]["gen_lp"][0] = float(np_nextafter(runs[first]["gen_lp"][0]))
            _log("TAMPER logprob: nudged one engine logprob by one float32 ulp")
        cmp = compare_step(runs, slice_by_sid(lp, cu, order), order)
        try:
            gate = check_logprob_gate(
                {"isoexec_gate/mean_abs_diff": cmp["max_abs_diff"], "isoexec_gate/max_abs_diff": cmp["max_abs_diff"]},
                CONTRACTED,
                audited=True,
                step=k + 1,
            )
        except Refusal as e:
            return _refused(f"logprob gate (step {k})", e)
        # CHECK 6, both sides, after the first REAL step: the engine has prefilled, decoded and
        # sampled, and the trainer has scored, so every censused kernel has had its chance to run.
        if k == 0:
            try:
                report["engagement"] = {
                    "engine": checks_engagement(wrapper, wrapper.table, side="engine"),
                    "trainer": checks_engagement(trainer, trainer.ops, side="trainer"),
                }
            except Refusal as e:
                return _refused("engagement", e)
        t_score = time.time() - ts - t_gen
        st = optimizer_step(trainer, opt, full, order, dev)
        t_opt = time.time() - ts - t_gen - t_score
        wv = f"{run_id}:{k + 1}"
        try:
            sy = sync_to_engine(
                trainer, wrapper, weight_version=wv, tamper_weights=(args.tamper == "weights" and k == 0)
            )
        except Refusal as e:
            return _refused(f"weight sync (step {k})", e)
        row = {
            "step": k,
            "gen_tokens": sum(len(runs[s]["gen_ids"]) for s in order),
            "compared_tokens": cmp["tokens"],
            "max_abs_diff": cmp["max_abs_diff"],
            "n_diff": cmp["n_diff"],
            "zero_diff": cmp["ok"],
            "optimizer": st,
            "logprob_gate": gate,
            "sync": sy,
            "params_digest_after": params_digest(trainer),
            "wall": {
                "generate_s": round(t_gen, 2),
                "score_s": round(t_score, 2),
                "optimizer_s": round(t_opt, 2),
                "total_s": round(time.time() - ts, 2),
            },
            "detail": cmp["rows"],
        }
        steps.append(row)
        all_zero &= cmp["ok"]
        _log(
            f"step {k}: {cmp['tokens']} tokens compared, max|d|={cmp['max_abs_diff']:.3e}, n_diff={cmp['n_diff']} "
            f"-> {'ZERO' if cmp['ok'] else 'NONZERO'} | loss {st['loss']:.6f} |g| {st['grad_norm']:.2f} | "
            f"sync {sy['emitted']} tensors | {row['wall']['total_s']}s"
        )
    report["steps"] = steps
    report["digests_distinct"] = len({s["params_digest_after"] for s in steps}) == len(steps)
    report["RESULT"] = "PASS" if (all_zero and report["digests_distinct"]) else "FAIL"
    if expected_field:
        # The run finished. Under --tamper that is the failure: a perturbation nobody refused is a
        # check that is not wired, and a green run is exactly what it looks like.
        report["RESULT"] = "FAIL"
        report["tamper"]["refused"] = False
        _log(f"RESULT: FAIL -- --tamper {args.tamper} ran to completion; {expected_field} never refused")
    with open(os.path.join(args.out, "endurance.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    lines = [
        f"# RL endurance: {report['RESULT']}",
        "",
        f"ckpt `{args.ckpt}`; {args.steps} steps x {args.prompts} prompts x {args.max_tokens} tokens; "
        f"trainer = eager host (TP=1, {args.optimizer} lr={args.lr}); engine = vLLM core_model host (TP=1)",
        "",
        "| step | tokens compared | max abs diff | n_diff | loss | grad norm | sync tensors | weights digest | s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in steps:
        lines.append(
            f"| {s['step']} | {s['compared_tokens']} | {s['max_abs_diff']:.1e} | {s['n_diff']} | "
            f"{s['optimizer']['loss']:.6f} | {s['optimizer']['grad_norm']:.2f} | {s['sync']['emitted']} | "
            f"`{s['params_digest_after']}` | {s['wall']['total_s']} |"
        )
    lines += [
        "",
        f"- every step zero-diff: **{all_zero}**",
        f"- weights moved every step (distinct digests): **{report['digests_distinct']}**",
    ]
    with open(os.path.join(args.out, "endurance.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    _log(f"RESULT: {report['RESULT']} (all steps zero-diff={all_zero}, weights moved={report['digests_distinct']})")
    return 0 if report["RESULT"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
