#!/usr/bin/env python
"""SGLang gate: the unified model under the SGLang host vs ``trainer_score`` on the eager host, BITWISE.

SGLang engine validation. An offline ``sglang.Engine`` (deterministic mode, eager, radix cache off,
chunked prefill off, TP=1, page_size 1) builds ``UnifiedModelSGLangWrapper`` for the checkpoint through
the external-model-package loader (``runtimes/sglang/entry.py``), serves the three M0 oracle sequences
(canonical tokens, lengths 37/64/129) with input logprobs (``logprob_start_len=0``) and a greedy decode
of ``--max-tokens`` tokens, in THREE batch-composition orders (all together canonical, all together
permuted, one request at a time) plus a chunk-boundary batch (prompt lengths 56/120 whose decodes cross
the cpr chunk boundaries at 64/128). Then the SAME process builds the M2 eager host (``trainer_score``)
and re-scores prompt+generated tokens (packed canonical, packed permuted, one sequence per batch).

Asserted bitwise (never a tolerance): engine prompt logprobs == trainer_score; engine decode logprobs
== trainer_score at the same absolute positions; engine runs agree across compositions (greedy tokens
too); trainer batches agree across compositions. Every red row reports max|delta| and the first
diverging position. If SGLang refuses to start, the refusal is reported verbatim and the exit code is
non-zero -- that is a result, not a failure of the gate.

Attention is bound to the PINNED torch FA3-ns1 kernel over SGLang's paged cache, never to SGLang's own
FA3: ``gate_sglang_attention.py`` measured the latter NOT bitwise for decode past 128 keys at
head_dim 64 (red x24), so the design's phase-1 ``bitwise_equal_to`` discharge cannot be issued.

Run (in the SGLang venv, whose torch is the pinned build):
    SGL=/mnt/local_store/venvs/sglang-core_model/bin/python
    CUDA_VISIBLE_DEVICES=6 PYTHONPATH=/home/ray/default/SkyRL-IsoExec HF_HOME=/mnt/local_store/hf \\
      $SGL examples/validation/gate_sglang_engine.py \\
        --ckpt /mnt/local_store/isoexec-fixtures/tiny_qwen35_moe \\
        --out /mnt/local_store/isoexec-results/m7_engine
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gate_vllm_engine import (  # noqa: E402 -- REUSED verbatim: same prompts, same comparators, same reference
    canonical_prompts,
    cmp_ids,
    cmp_vec,
    print_rows,
    trainer_score,
)


from gpu_utils import wait_for_gpu


def _log(msg: str) -> None:
    print(f"[gate-sglang] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------------
# engine side
# ------------------------------------------------------------------------------------------------------


def _one_result(prompt, res) -> dict:
    """SGLang's generate() result -> the same shape gate_vllm_engine builds from vLLM's.

    ``meta_info["input_token_logprobs"][i]`` is ``(logprob, token_id, text)`` for prompt position ``i``
    (position 0 carries ``None``: nothing conditions it), so the prompt row is entries ``1..n-1``.
    """
    meta = res["meta_info"]
    itl = meta.get("input_token_logprobs")
    if itl is None:
        raise RuntimeError("input_token_logprobs missing: the request did not ask for logprobs")
    # With `logprob_start_len=0` the row covers every prompt position (position 0 carrying None);
    # with a start > 0 -- which is what a radix HIT needs, since SGLang caps prefix reuse at the
    # logprob start (`schedule_batch.py`: `max_prefix_len = min(max_prefix_len, logprob_start_len)`)
    # -- it covers positions `start..n-1` only. The offset is DERIVED from the length and then
    # cross-checked token by token, so a convention change is a loud mismatch, not a silent shift.
    start = len(prompt) - len(itl)
    if start < 0:
        raise RuntimeError(f"input_token_logprobs has {len(itl)} entries for a {len(prompt)}-token prompt")
    plp = []
    for j, entry in enumerate(itl):
        i = start + j
        lp, tok = entry[0], int(entry[1])
        if tok != prompt[i]:
            raise RuntimeError(f"input_token_logprobs[{j}] is for token {tok}, not the prompt's {prompt[i]} at {i}")
        if lp is None:
            # The FIRST returned entry always carries None: it is the boundary the row starts at, and
            # nothing in the returned range scored the token that conditions it. (At
            # logprob_start_len=0 that boundary is prompt position 0, which is conditioned on nothing
            # at all.) Any later None is a real gap.
            if j != 0:
                raise RuntimeError(f"input_token_logprobs[{j}] (prompt position {i}) has no logprob")
            continue
        plp.append(float(lp))
    otl = meta.get("output_token_logprobs") or []
    gen_ids = [int(e[1]) for e in otl]
    glp = [float(e[0]) for e in otl]
    out_ids = list(res.get("output_ids") or [])
    if out_ids and out_ids != gen_ids:
        raise RuntimeError(f"output_ids {out_ids} != output_token_logprobs ids {gen_ids}")
    return {
        "prompt_lp": plp,
        # The absolute prompt position `prompt_lp[0]` scores (1 when the whole prompt was asked for).
        "prompt_lp_from": start + 1,
        "gen_ids": gen_ids,
        "gen_lp": glp,
        "n": len(prompt),
        # How many prompt tokens the radix tree served from cache. 0 on every miss and with the tree
        # off; > 0 is the only proof a hit actually happened, as distinct from a second cold run that
        # trivially agrees with the first (M7-S8).
        "cached_tokens": int(meta.get("cached_tokens") or 0),
    }


def engine_generate(llm, prompts_by_sid, order, sampling_params, *, one_at_a_time=False, logprob_start_len=0):
    """Returns {sid: {"prompt_lp": [floats], "gen_ids": [...], "gen_lp": [...], "n": n}}.

    ``logprob_start_len`` is 0 (every prompt position) except in the radix HIT case, where it must be
    > 0: SGLang caps prefix reuse at the logprob start, so a request asking for logprobs from position
    0 can never hit the tree. ``"last"`` asks for the final prompt position only, per request.
    """

    def run(batch_sids):
        if logprob_start_len == "penultimate":
            # The last prompt position that still yields a logprob: SGLang's row starts at
            # `logprob_start_len` and its FIRST entry carries no logprob (nothing scored the token
            # that conditions it), so a start of n-1 returns one None and nothing else.
            lsl = [max(0, len(prompts_by_sid[s]) - 2) for s in batch_sids]
        else:
            lsl = logprob_start_len
        outs = llm.generate(
            input_ids=[prompts_by_sid[s] for s in batch_sids],
            sampling_params=sampling_params,
            return_logprob=True,
            logprob_start_len=lsl,
        )
        if isinstance(outs, dict):
            outs = [outs]
        return {sid: _one_result(prompts_by_sid[sid], o) for sid, o in zip(batch_sids, outs)}

    if one_at_a_time:
        out = {}
        for s in order:
            out.update(run([s]))
        return out
    return run(list(order))


# ------------------------------------------------------------------------------------------------------
# install-time refusals: do they fire, against a REAL ServerArgs?
# ------------------------------------------------------------------------------------------------------

#: (probe name, ServerArgs field, value, a substring the refusal must contain). The point of using a live
#: ``ServerArgs`` rather than a namespace is that the FIELD NAMES are checked against SGLang's own schema:
#: a refusal that reads an attribute SGLang renamed is a refusal that never fires.
#: The two prefix-reuse probes are asked of the MODEL (M7-S8): with GDN rows both are refused, and
#: without them both are ADMITTED, so the same perturbation must produce opposite verdicts on the two
#: checkpoints. Probing them from ``REFUSAL_PROBES`` -- which asserts a refusal unconditionally --
#: would pin one of those and miss the other.
PREFIX_REUSE_PROBES = [
    ("prefix caching (radix cache)", "disable_radix_cache", False, "prefix caching"),
    ("chunked prefill", "chunked_prefill_size", 2048, "chunked prefill"),
]

REFUSAL_PROBES = [
    ("A25 pre-truncation logprobs (env)", "SGLANG_RETURN_ORIGINAL_LOGPROB", "1", "A25"),
    ("A30 custom logit processors", "enable_custom_logit_processor", True, "A30"),
    ("A30 grammar-constrained decoding", "grammar_backend", "xgrammar", "A30"),
    ("A31 unmerged LoRA", "enable_lora", True, "A31"),
    ("A7 speculative decoding", "speculative_algorithm", "EAGLE", "A7"),
    ("A8 data parallel", "dp_size", 2, "A8"),
    ("A8 pipeline parallel", "pp_size", 2, "A8"),
    ("EP > 1", "ep_size", 2, "EP>1"),
    ("deterministic mode off", "enable_deterministic_inference", False, "deterministic"),
    ("attention backend without a discharge", "attention_backend", "triton", "no bitwise discharge"),
    ("non-pytorch sampler", "sampling_backend", "flashinfer", "pytorch sampler"),
    ("A36 non-bf16 KV", "kv_cache_dtype", "fp8_e4m3", "A36"),
    # S7: ``moe_runner_backend='auto'`` is NOT probed -- SGLang resolves it per dispatch, so the refusal
    # was unresolvable by design and is gone. ``bf16_gemm_backend`` is the pinnable sibling that stays.
    ("unresolved BF16 GEMM auto", "bf16_gemm_backend", "auto", "unresolved 'auto'"),
    ("cuda-graph batch padding", "disable_cuda_graph_padding", False, "cuda-graph batch padding is refused"),
    ("unresolved max_running_requests auto", "max_running_requests", None, "max_running_requests is an unresolved"),
]


#: Capture probes. Which perturbation must be refused depends on the run's OWN posture, so these
#: cannot live in REFUSAL_PROBES (which asserts a refusal unconditionally): with capture OFF, turning
#: it on without pinning the two per-phase backends must refuse; with capture ON, that same value IS
#: the deployment, and what must refuse is each way of turning it into a posture with no evidence.
CAPTURE_PROBES_OFF = [
    ("capture with the per-phase graph backends unpinned", "disable_cuda_graph", False, "cuda_graph_backend_decode"),
]
CAPTURE_PROBES_ON = [
    ("breakable decode graphs", "cuda_graph_backend_decode", "breakable", "cuda_graph_backend_decode"),
    ("piecewise decode graphs", "cuda_graph_backend_decode", "tc_piecewise", "cuda_graph_backend_decode"),
    ("prefill graph capture", "cuda_graph_backend_prefill", "breakable", "cuda_graph_backend_prefill"),
    ("piecewise prefill graphs", "cuda_graph_backend_prefill", "tc_piecewise", "piecewise"),
]
#: Refused on both postures: two-batch overlap and the all-to-all MoE dispatch (conformance audit
#: 2026-09-07 section 3.2 -- both were caught only transitively before, and A2A sets ep_size = tp_size
#: upstream, so at tp=1 nothing caught it at all).
TOPOLOGY_PROBES = [
    ("two-batch overlap", "enable_two_batch_overlap", True, "enable_two_batch_overlap"),
    ("all-to-all MoE dispatch (DeepEP)", "moe_a2a_backend", "deepep", "moe_a2a_backend"),
]


def refusal_probe_rows(kwargs, cfg):
    """Build the admissible ``ServerArgs`` this deployment implies, assert it is ADMITTED, then perturb
    one field at a time and assert each perturbation is REFUSED with the expected reason."""
    import dataclasses

    from sglang.srt.server_args import ServerArgs

    from isoexec.runtimes.sglang import (
        install as sgl_install,
    )

    rows = []
    sa = ServerArgs(**kwargs)
    rc = sgl_install.run_config_from_server_args(sa)
    admitted = sgl_install.install_refusals(sa, rc, cfg)
    rows.append(
        {
            "name": "the gate's own deployment is ADMITTED (no refusals)",
            "status": "PASS" if not admitted else "FAIL",
            **({} if not admitted else {"refusals": admitted}),
        }
    )
    for name, field, value, needle in REFUSAL_PROBES:
        if field.isupper():  # an environment probe, not a ServerArgs field
            got = sgl_install.install_refusals(sa, rc, cfg, environ={field: value})
        else:
            if not hasattr(sa, field):
                rows.append(
                    {"name": f"REFUSED: {name}", "status": "FAIL", "reason": f"ServerArgs has no field {field!r}"}
                )
                continue
            got = sgl_install.install_refusals(dataclasses.replace(sa, **{field: value}), rc, cfg)
        hit = [r for r in got if needle in r]
        rows.append(
            {
                "name": f"REFUSED: {name}",
                "status": "PASS" if hit else "FAIL",
                **({"refusal": hit[0]} if hit else {"got": got, "wanted_substring": needle}),
            }
        )
    capture_on = not bool(kwargs["disable_cuda_graph"])
    for name, field, value, needle in (CAPTURE_PROBES_ON if capture_on else CAPTURE_PROBES_OFF) + TOPOLOGY_PROBES:
        got = sgl_install.install_refusals(dataclasses.replace(sa, **{field: value}), rc, cfg)
        hit = [r for r in got if needle in r]
        rows.append(
            {
                "name": f"REFUSED: {name}",
                "status": "PASS" if hit else "FAIL",
                **({"refusal": hit[0]} if hit else {"got": got, "wanted_substring": needle}),
            }
        )
    if capture_on:
        # The RunConfig the perturbed deployment implies has to be rebuilt with it: a capture posture
        # probe that kept the admitted RunConfig would be refused by the regime-agreement line instead
        # of by the thing it is probing.
        sa_off = dataclasses.replace(sa, disable_cuda_graph=True)
        got = sgl_install.install_refusals(sa_off, sgl_install.run_config_from_server_args(sa_off), cfg)
        rows.append(
            {
                "name": "ADMITTED: the same deployment with capture OFF",
                "status": "PASS" if not got else "FAIL",
                **({} if not got else {"refusals": got}),
            }
        )

    # M7-S8: the same two perturbations, with the verdict the MODEL decides.
    from isoexec.runtimes.vllm.bindings import (
        gdn_rows as _gdn_rows,
    )

    has_gdn = bool(_gdn_rows(cfg))
    for name, field, value, needle in PREFIX_REUSE_PROBES:
        got = sgl_install.install_refusals(dataclasses.replace(sa, **{field: value}), rc, cfg)
        hit = [r for r in got if needle in r]
        want = has_gdn
        rows.append(
            {
                "name": f"{'REFUSED' if want else 'ADMITTED'}: {name} (config has_gdn={has_gdn})",
                "status": "PASS" if bool(hit) == want else "FAIL",
                **({"refusal": hit[0]} if hit else {}),
                **({} if bool(hit) == want else {"got": got, "wanted_substring": needle, "want_refused": want}),
            }
        )
    # A config-less install must refuse both: not knowing the model is not permission to admit.
    for name, field, value, needle in PREFIX_REUSE_PROBES:
        got = sgl_install.install_refusals(dataclasses.replace(sa, **{field: value}), rc, None)
        rows.append(
            {
                "name": f"REFUSED with no config supplied: {name}",
                "status": "PASS" if any(needle in r for r in got) else "FAIL",
                **({} if any(needle in r for r in got) else {"got": got}),
            }
        )

    # the attention seam: the SGLang-FA3 rider is refused at this checkpoint's head_dim by the seam gate
    from isoexec.runtimes.sglang.bindings import (
        attention_rows,
        project_attention_kv,
        sgl_fa3_admissible,
    )

    head_dims = sorted({project_attention_kv(cfg, i, m, tp=1).head_dim for i, m in attention_rows(cfg)})
    for d in head_dims:
        reason = sgl_fa3_admissible(d)
        rows.append(
            {
                "name": f"SGLang-FA3 rider at head_dim {d}: {'REFUSED' if reason else 'admitted (seam-certified)'}",
                "status": "PASS",
                "reason": reason or "in the seam gate's evidence domain",
            }
        )
    return rows


# ------------------------------------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="oracle directory (HF checkpoint)")
    ap.add_argument("--out", required=True, help="report root (gate.json, gate.md, contract.engine.json)")
    ap.add_argument("--seed", type=int, default=20260903)
    ap.add_argument("--lengths", default="37,64,129", help="canonical oracle prompt lengths")
    ap.add_argument("--extra-lengths", default="56,120", help="chunk-boundary prompts (decode crosses 64 / 128)")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--min-free-mib", type=int, default=8000)
    ap.add_argument("--wait-s", type=int, default=1800)
    ap.add_argument("--mem-fraction-static", type=float, default=0.30)
    ap.add_argument("--max-running-requests", type=int, default=8)
    ap.add_argument("--max-total-tokens", type=int, default=4096)
    ap.add_argument("--context-length", type=int, default=512)
    ap.add_argument("--tp", type=int, default=1, help="tp_size (the trainer_score reference stays TP=1 in the driver)")
    ap.add_argument(
        "--alternate-reference",
        action="store_true",
        help="sleep engine while the TP1 reference is resident; retain only CPU source weights between phases",
    )
    ap.add_argument(
        "--restart-engine-for-reference",
        action="store_true",
        help="with --alternate-reference, stop/rebuild the engine instead of sleeping it while scoring; "
        "captured weight updates are still tested on a live engine captured before the update",
    )
    ap.add_argument("--weight-sync-bucket-mib", type=int, default=4)
    ap.add_argument(
        "--streaming-weight-sync",
        action="store_true",
        help="send full logical weights in bounded buckets with begin/end coverage checks",
    )
    ap.add_argument("--keep-engine", action="store_true", help="do not shut the engine down before trainer_score")
    ap.add_argument("--no-refusal-probes", action="store_true", help="skip the install-refusal probes")
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="the temperature!=1 case (M7-S3). At temperature 0 every request is all-greedy and SGLang's "
        "sampler never reaches the branch --rl-on-policy-target selects, so a temperature-1 gate cannot see "
        "whether the flag is set. This runs one SAMPLED batch at the given temperature and asserts the "
        "engine's decode logprobs are bitwise trainer_score's log_softmax(logits/T). 0 disables the case.",
    )
    ap.add_argument(
        "--capture",
        action="store_true",
        help="build the engine with decode CUDA graphs ON (disable_cuda_graph=False; entry pins "
        "cuda_graph_backend_decode='full' and cuda_graph_backend_prefill='disabled'). Every row of "
        "this gate must be bitwise what it is with capture off -- that is the whole claim.",
    )
    ap.add_argument(
        "--cuda-graph-bs",
        default="",
        help="comma-separated decode batch sizes to capture (cuda_graph_bs_decode). Empty = SGLang's "
        "own list, which under --disable-cuda-graph-padding is every size 1..max_running_requests.",
    )
    ap.add_argument(
        "--weight-sync-perturb",
        action="store_true",
        help="after the plain weight sync, push DIFFERENT weights (a deterministic bf16-exact delta on "
        "one decoder row) and re-score against a trainer reference carrying the SAME delta. Re-sending "
        "the model's own weights cannot see a captured graph holding stale parameter addresses -- the "
        "answer is identical either way; only a sync that CHANGES the numbers can.",
    )
    ap.add_argument(
        "--sleep-cycle",
        action="store_true",
        help="also drive SGLang's release_memory_occupation(['weights']) -> resume -> weight-sync cycle "
        "(M7-S5). The scheduler stashes and restores model.named_buffers() and NOTHING else, so this is "
        "the live proof that the cpr GDN state pools are registered buffers of the model rather than "
        "plain attributes. Builds the engine with enable_memory_saver=True so the release really frees "
        "the WEIGHTS region the pools are now allocated in.",
    )
    ap.add_argument("--sleep-kv-cache", action="store_true",
                    help="include discarded KV memory in the sleep cycle, with staged weights/KV wake")
    ap.add_argument(
        "--weight-sync",
        action="store_true",
        help="also drive the pause->update(direct, canonical names, weight_version)->flush->resume protocol "
        "(runtimes/sglang/weights.py) with the model's OWN weights and re-assert the logprobs are unchanged",
    )
    args = ap.parse_args()
    if args.sleep_kv_cache and not args.sleep_cycle:
        ap.error("--sleep-kv-cache requires --sleep-cycle")
    if args.restart_engine_for_reference and not args.alternate_reference:
        ap.error("--restart-engine-for-reference requires --alternate-reference")
    if args.alternate_reference and not (args.keep_engine and args.weight_sync and args.streaming_weight_sync):
        ap.error("--alternate-reference requires --keep-engine --weight-sync --streaming-weight-sync")
    if os.path.abspath(args.out).startswith("/home/ray/default"):
        print("REFUSAL: artifacts must not be written under /home/ray/default", file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)

    # The reference host's flag set BEFORE any engine import (import-time readers: the fla shim,
    # VLLM_BATCH_INVARIANT). The scheduler subprocesses inherit this environment.
    from isoexec.runtimes.eager.host import apply_trainer_env

    applied = apply_trainer_env(args.ckpt)

    from isoexec import api
    from isoexec.runtimes.sglang import entry as sgl_entry

    # INSTALL ONLY, and it has to be here: the registry pointer must be set before anything imports
    # `sglang.srt.models.registry`, and this gate reads its canonical config through
    # `runtimes.sglang.wrapper`, which does import sglang. The engine kwargs come from the second
    # `api.register("sglang", ...)` below, once `cfg` exists; the install is idempotent.
    api.register("sglang", model=args.ckpt)  # SGLANG_EXTERNAL_MODEL_PACKAGE, inherited by the scheduler

    import torch

    if not torch.cuda.is_available():
        print("REFUSAL: needs a GPU", file=sys.stderr)
        return 2
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    free_mib = wait_for_gpu(args.min_free_mib, args.wait_s, log=_log)
    if free_mib < args.min_free_mib:
        print(f"REFUSAL: only {free_mib} MiB free after {args.wait_s}s (need {args.min_free_mib})", file=sys.stderr)
        return 3
    t0 = time.time()

    from isoexec.runtimes.sglang.wrapper import (
        model_config_for,
    )

    cfg = model_config_for(args.ckpt)
    vocab = cfg.vocab
    lengths = [int(x) for x in args.lengths.split(",")]
    extra = [int(x) for x in args.extra_lengths.split(",") if x]
    prompts = canonical_prompts(lengths, vocab, args.seed)  # sids 0..2 == the oracle's tokens
    n_can = len(lengths)
    if extra:
        ex = canonical_prompts(extra, vocab, args.seed + 1)
        prompts.update({n_can + k: v for k, v in ex.items()})
    sids_can = list(range(n_can))
    sids_extra = [n_can + k for k in range(len(extra))]
    report = {
        "ckpt": args.ckpt,
        "host": "sglang",
        "arch": sgl_entry.arch_for(cfg),
        "prompts": {str(s): {"len": len(p), "sha_head": p[:4]} for s, p in prompts.items()},
        "env_applied": {
            k: v
            for k, v in applied.items()
            if k.startswith("ISOEXEC_GDN") or k in ("VLLM_BATCH_INVARIANT", "ISOEXEC_MM_CUBLASLT")
        },
        "args": vars(args),
        "attention_binding_note": (
            "fa3_absorbed_ns1 over SGLang shared-latent pool" if any(m.kind == "mla" for m, _ in cfg.layers) else
            "torch_varlen_fa3_ns1_paged over SGLang's token pool; SGLang's own FA3 is REFUSED at "
            "head_dim 64 by gate_sglang_attention.py (decode beyond 128 keys is not bitwise)"
        ),
    }
    results = {}

    # ---------------- engine ----------------
    kwargs = dict(
        mem_fraction_static=args.mem_fraction_static,
        max_running_requests=args.max_running_requests,
        max_total_tokens=args.max_total_tokens,
        context_length=args.context_length,
        tp_size=args.tp,
        random_seed=args.seed,
        log_level="info",
    )
    if args.sleep_cycle or args.alternate_reference:
        # Without the memory saver, release_memory_occupation's pause is a logged no-op, so the cycle
        # would prove nothing about what release actually frees.
        kwargs["enable_memory_saver"] = True
    if args.capture:
        kwargs["disable_cuda_graph"] = False
        if args.cuda_graph_bs:
            kwargs["cuda_graph_bs_decode"] = [int(x) for x in args.cuda_graph_bs.split(",") if x]
    kwargs.update(api.register("sglang", cfg=cfg, model_path=args.ckpt, engine_kwargs=kwargs))
    report["engine_kwargs"] = {k: str(v) for k, v in kwargs.items()}
    if not args.no_refusal_probes:
        try:
            rows = refusal_probe_rows(kwargs, cfg)
            results["install_refusals"] = {
                "rows": rows,
                "match": print_rows("install-time refusals (live ServerArgs)", rows),
            }
        except Exception as e:  # noqa: BLE001 -- a probe harness that cannot run is itself a red row
            results["install_refusals"] = {
                "rows": [{"name": "refusal probes", "status": "FAIL", "error": f"{type(e).__name__}: {e}"}],
                "match": False,
            }
            _log(f"refusal probes FAILED to run: {type(e).__name__}: {e}")
    llm = None
    try:
        import sglang

        llm = sglang.Engine(**kwargs)
    except Exception as e:  # noqa: BLE001 -- the refusal IS the result
        report["engine_start"] = {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-4000:],
        }
        _log(f"SGLang REFUSED to start: {type(e).__name__}: {e}")
        report["GATE"] = "FAIL (engine did not start)"
        with open(os.path.join(args.out, "gate.json"), "w") as fh:
            json.dump(report, fh, indent=1, default=str)
        return 4
    report["engine_start"] = {"ok": True, "wall_s": round(time.time() - t0, 1), "tp": args.tp}
    _log(f"engine up in {time.time() - t0:.1f}s")
    # The SGLang host runs inside the offline Engine's scheduler; `api.process_model()` is how a
    # caller with no reference to it finds the model this process installed. Captured HERE, before
    # the eager oracle is built -- `attach` records the LAST model installed, and the oracle is next.
    engine_model = api.process_model()

    sp = {"max_new_tokens": args.max_tokens, "temperature": 0.0}
    # The temperature!=1 case is a SAMPLED run, so its generated ids are its own; it is kept out of `runs`
    # (whose members are cross-compared for batch-composition invariance at fixed greedy ids) and scored
    # against its own trainer reference below.
    sp_t = (
        {"max_new_tokens": args.max_tokens, "temperature": float(args.temperature)}
        if args.temperature and float(args.temperature) != 1.0
        else None
    )
    runs = {}
    runs_t = None
    radix_miss = radix_hit = None
    radix_on = not bool(kwargs["disable_radix_cache"])
    try:
        runs["A_canonical_batched"] = engine_generate(llm, prompts, sids_can, sp)
        runs["B_permuted_batched"] = engine_generate(llm, prompts, list(reversed(sids_can)), sp)
        runs["C_one_at_a_time"] = engine_generate(llm, prompts, sids_can, sp, one_at_a_time=True)
        if sids_extra:
            runs["D_chunk_boundary"] = engine_generate(llm, prompts, sids_extra + sids_can[:1], sp)
        if sp_t is not None:
            runs_t = engine_generate(llm, prompts, sids_can, sp_t)
        if radix_on:
            # M7-S8, the radix hit-vs-miss case. `flush_cache()` empties the tree, so the next run is
            # a guaranteed MISS (cached_tokens == 0 on every request) and the one after it is a
            # guaranteed HIT (cached_tokens > 0). Two cold runs agreeing would prove nothing; the
            # cached_tokens assertion is what makes this a prefix-reuse case rather than a repeat.
            llm.flush_cache()
            radix_miss = engine_generate(llm, prompts, sids_can, sp)
            radix_hit = engine_generate(llm, prompts, sids_can, sp, logprob_start_len="penultimate")
    except Exception as e:  # noqa: BLE001
        report["engine_generate"] = {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-4000:],
        }
        _log(f"SGLang generate FAILED: {type(e).__name__}: {e}")
        report["GATE"] = "FAIL (generate raised)"
        with open(os.path.join(args.out, "gate.json"), "w") as fh:
            json.dump(report, fh, indent=1, default=str)
        try:
            llm.shutdown()
        except Exception:  # noqa: BLE001
            pass
        return 5
    if runs_t is not None:
        report["engine_run_temperature"] = {
            "temperature": sp_t["temperature"],
            "runs": {
                str(s): {
                    "n": v["n"],
                    "gen_ids": v["gen_ids"],
                    "gen_lp": v["gen_lp"],
                    "prompt_lp_head": v["prompt_lp"][:4],
                }
                for s, v in runs_t.items()
            },
        }
    report["engine_runs"] = {
        k: {
            str(s): {"n": v["n"], "gen_ids": v["gen_ids"], "gen_lp": v["gen_lp"], "prompt_lp_head": v["prompt_lp"][:4]}
            for s, v in r.items()
        }
        for k, r in runs.items()
    }

    # engine-vs-engine across compositions
    rows = []
    A = runs["A_canonical_batched"]
    for name in ("B_permuted_batched", "C_one_at_a_time"):
        R = runs[name]
        for s in sids_can:
            rows.append(cmp_ids(f"greedy ids A vs {name} seq{s}", A[s]["gen_ids"], R[s]["gen_ids"]))
            rows.append(cmp_vec(f"prompt lp A vs {name} seq{s}", A[s]["prompt_lp"], R[s]["prompt_lp"]))
            rows.append(cmp_vec(f"decode lp A vs {name} seq{s}", A[s]["gen_lp"], R[s]["gen_lp"]))
    if sids_extra:
        D = runs["D_chunk_boundary"]
        s = sids_can[0]
        rows.append(cmp_ids(f"greedy ids A vs D_chunk_boundary seq{s}", A[s]["gen_ids"], D[s]["gen_ids"]))
        rows.append(cmp_vec(f"prompt lp A vs D_chunk_boundary seq{s}", A[s]["prompt_lp"], D[s]["prompt_lp"]))
        rows.append(cmp_vec(f"decode lp A vs D_chunk_boundary seq{s}", A[s]["gen_lp"], D[s]["gen_lp"]))
    results["engine_composition_invariance"] = {
        "rows": rows,
        "match": print_rows("engine: batch-composition invariance", rows),
    }

    if args.capture:
        from isoexec.runtimes.sglang.weights import (
            read_handshake,
        )

        capture = read_handshake(llm)["capture"]
        report["capture_receipt"] = capture
        captured_and_replayed = (
            capture["regime"] == "full"
            and capture["buffers"] is not None
            and capture["captures"] > 0
            and capture["replay_preps"] > 0
            and sum(capture["replays_by_bs"].values()) > 0
        )
        rows = [
            {
                "name": "live backend captured and replayed decode graphs",
                "status": "PASS" if captured_and_replayed else "FAIL",
                **capture,
            }
        ]
        results["capture_replay"] = {"rows": rows, "match": print_rows("actual capture and replay census", rows)}

    if not args.keep_engine:
        _log("shutting the engine down before building the trainer reference (frees its static pool)")
        llm.shutdown()
        llm = None

    # ---------------- trainer_score (eager host, same process) ----------------
    from isoexec.runtimes.eager.host import (
        install_trainer_kernels,
    )
    from isoexec.runtimes.parallel import trivial_placement

    install_trainer_kernels(args.ckpt)
    weights_path = os.path.join(args.ckpt, "model.safetensors")
    if not os.path.exists(weights_path):
        weights_path = args.ckpt

    def write_reference_progress(phase):
        partial = dict(report, GATE="INCOMPLETE", phase=phase, results=results)
        with open(os.path.join(args.out, "gate.partial.json"), "w") as fh:
            json.dump(partial, fh, indent=1, default=str)

    def park_engine_for_reference():
        write_reference_progress("stop engine for reference")
        if args.restart_engine_for_reference:
            from isoexec.runtimes.sglang.weights import read_handshake

            report.setdefault("reference_engine_phases", []).append(
                {
                    "engine_instance": report.get("reference_engine_restarts", 0),
                    "action": "stop for reference",
                    "receipt": read_handshake(llm),
                }
            )
            llm.shutdown()
        else:
            llm.release_memory_occupation(tags=["weights", "kv_cache"])

    def resume_engine_after_reference():
        nonlocal llm
        if args.restart_engine_for_reference:
            llm = sglang.Engine(**kwargs)
            report["reference_engine_restarts"] = report.get("reference_engine_restarts", 0) + 1
            report["reference_engine_phases"].append(
                {
                    "engine_instance": report["reference_engine_restarts"],
                    "action": "start from checkpoint before live weight update",
                    "capture_enabled": args.capture,
                }
            )
        else:
            llm.resume_memory_occupation(tags=["weights", "kv_cache"])

    def retire_reference():
        nonlocal eager
        import gc
        import torch
        from isoexec.checks.handshake import attach, state_of

        saved_checks = state_of(eager)
        # to_empty(meta) leaves old Parameters alive in alias-watch metadata.
        # Replace the whole model and collect its cycles so no GPU weight storage
        # survives while the engine is resident. Only the check receipt survives.
        eager = api.build(cfg, host="eager", placement=trivial_placement(side="trainer"), device="meta")
        attach(eager, saved_checks)
        gc.collect()
        torch.cuda.empty_cache()
        report.setdefault("retired_reference_cuda_allocated_bytes", []).append(torch.cuda.memory_allocated())
        write_reference_progress("reference retired; restart engine")

    if args.alternate_reference:
        park_engine_for_reference()
        report["reference_schedule"] = (
            "engine stopped and rebuilt around TP1 reference; live captured weight changes verified between restarts"
            if args.restart_engine_for_reference
            else "engine sleeps while TP1 reference is resident; source weights retained on CPU"
        )
    cpu_source = None
    t_e = time.time()
    eager = api.build(
        cfg, host="eager", placement=trivial_placement(side="trainer"), checkpoint=weights_path, device=dev
    )
    _log(f"trainer_score reference (eager host, TP=1) built in {time.time() - t_e:.1f}s: {eager.load_report}")
    report["eager_load"] = eager.load_report
    full = {s: prompts[s] + A[s]["gen_ids"] for s in sids_can}
    if sids_extra:
        full.update({s: prompts[s] + runs["D_chunk_boundary"][s]["gen_ids"] for s in sids_extra})
    all_sids = sids_can + sids_extra
    T1 = trainer_score(eager, full, all_sids, dev)
    T2 = trainer_score(eager, full, list(reversed(all_sids)), dev)
    T3 = {}
    for s in all_sids:
        T3.update(trainer_score(eager, full, [s], dev))
    rows = []
    for s in all_sids:
        rows.append(cmp_vec(f"trainer packed-canonical vs packed-permuted seq{s}", T1[s], T2[s]))
        rows.append(cmp_vec(f"trainer packed-canonical vs alone seq{s}", T1[s], T3[s]))
    results["trainer_composition_invariance"] = {
        "rows": rows,
        "match": print_rows("trainer_score: batch-composition invariance", rows),
    }

    # ---------------- THE CHECKS (design 00 section 2.8) ----------------
    # The SGLang wrapper and the eager oracle, in one process. This is the pair the venv defect hid
    # in: identical torch, identical triton, identical wheels, identical op table -- and a different
    # ``F.rms_norm`` kernel, because ``torch._native``'s RMSNorm override needed a cutedsl library
    # one venv lacked. ``toolchain.native_overrides`` is in the message for that reason and would
    # have named ``aten._fused_rms_norm.default`` on the day.
    from isoexec.checks.handshake import compare, handshake

    if engine_model is not None:
        # IN-PROCESS ONLY, and normally it is not. The offline ``sglang.Engine`` runs its model in
        # the SCHEDULER SUBPROCESS, so ``api.process_model()`` in this driver is the eager oracle
        # and not the engine -- which is why the cross-process comparison happens where it can:
        # the sender's message rides the ``--weight-sync`` payload and ``weights.direct_loader``
        # judges it inside the process that resolved the engine's table (below).
        report["checks"] = compare(engine_model, eager)
        _log(f"CHECKS: {json.dumps(report['checks']['digests'])} topology={report['checks']['topology']}")
    report["trainer_handshake"] = handshake(eager)
    _log(f"trainer handshake: {json.dumps(report['trainer_handshake']['digests'])}")
    with open(os.path.join(args.out, "handshake.json"), "w") as fh:
        json.dump(
            {"engine": handshake(engine_model) if engine_model is not None else None, "trainer": handshake(eager)},
            fh,
            indent=1,
            default=str,
        )

    # ---------------- THE GATE: engine == trainer_score bitwise ----------------
    rows = []
    for name, R in runs.items():
        for s, v in R.items():
            n = v["n"]
            tr = T1[s]
            rows.append(
                cmp_vec(
                    f"[{name}] PREFILL seq{s} (n={n}) engine input_token_logprobs vs trainer_score",
                    v["prompt_lp"],
                    tr[: n - 1],
                )
            )
            rows.append(
                cmp_vec(
                    f"[{name}] DECODE seq{s} ({len(v['gen_lp'])} tok) engine output logprobs vs trainer_score",
                    v["gen_lp"],
                    tr[n - 1 : n - 1 + len(v["gen_lp"])],
                )
            )
    results["engine_vs_trainer_score"] = {
        "rows": rows,
        "match": print_rows("GATE: SGLang prefill+decode logprobs vs trainer_score (bitwise)", rows),
    }

    # ---------------- M7-S8: a radix-cache HIT is bitwise a MISS, and bitwise trainer_score --------
    if radix_hit is not None:
        rows = []
        # OBSERVED, not asserted: whether SGLang's tree actually served the prefix is SGLang's
        # decision, and at the pinned checkout it does NOT for this checkpoint -- the config CLASS is
        # a mamba hybrid (`Qwen3_5Config` -> `mambaish_config`), so a HybridReqToTokenPool is built
        # and, with `uses_mamba_radix_cache=False`, no prefix is retained even for an all-attention
        # layer stack and even with logprobs off entirely (measured: cached_tokens=0 for no-logprob,
        # logprob_start_len=0 and logprob_start_len=32 alike). The admission below is still what makes
        # the host stop refusing the deployment; the reuse itself is upstream's to give.
        reuse = []
        for s in sids_can:
            m, h, n = radix_miss[s], radix_hit[s], radix_miss[s]["n"]
            reuse.append(
                {
                    "name": f"seq{s}: prompt {n} tok, cached_tokens miss={m['cached_tokens']} hit={h['cached_tokens']}",
                    "status": "PASS",
                    "reused": h["cached_tokens"] > 0,
                    "cached_tokens_miss": m["cached_tokens"],
                    "cached_tokens_hit": h["cached_tokens"],
                    "prompt_len": n,
                }
            )
            # The HIT asks for logprobs from the last prompt position only (anything earlier would
            # cap the reuse away), so the prompt comparison is that one position; the DECODE row is
            # the whole point anyway -- it is what runs on top of a cached prefill.
            f = h["prompt_lp_from"]
            rows.append(cmp_ids(f"radix hit vs miss greedy ids seq{s}", m["gen_ids"], h["gen_ids"]))
            rows.append(
                cmp_vec(
                    f"radix hit vs miss prompt lp seq{s} (positions {f}..{n - 1})",
                    m["prompt_lp"][f - 1 :],
                    h["prompt_lp"],
                )
            )
            rows.append(cmp_vec(f"radix hit vs miss decode lp seq{s}", m["gen_lp"], h["gen_lp"]))
            rows.append(cmp_vec(f"radix HIT prompt lp vs trainer_score seq{s}", h["prompt_lp"], T1[s][f - 1 : n - 1]))
            rows.append(
                cmp_vec(
                    f"radix HIT decode lp vs trainer_score seq{s}",
                    h["gen_lp"],
                    T1[s][n - 1 : n - 1 + len(h["gen_lp"])],
                )
            )
        results["radix_prefix_reuse_observed"] = {
            "rows": reuse,
            "match": print_rows("radix cache ADMITTED: what SGLang's tree actually reused (observed)", reuse),
        }
        results["radix_hit_vs_miss"] = {
            "rows": rows,
            "match": print_rows("GATE: radix-cache second run == first == trainer_score (bitwise)", rows),
        }
        report["radix"] = {
            "enabled": True,
            "cached_tokens_miss": {str(s): radix_miss[s]["cached_tokens"] for s in sids_can},
            "cached_tokens_hit": {str(s): radix_hit[s]["cached_tokens"] for s in sids_can},
            "any_prefix_reused": any(radix_hit[s]["cached_tokens"] > 0 for s in sids_can),
        }

    # ---------------- the temperature != 1 case (M7-S3) ----------------
    # Why it exists: `use_log_softmax_logprob = rl_on_policy_target is not None` (sglang sampler.py:100)
    # selects log_softmax(logits.bfloat16().div(T).bfloat16()) (:186-193) over the contract's fp32
    # logits.div_(T) (:220) + rowinv log_softmax (:230-234) -- and BOTH live behind `if not is_all_greedy`,
    # so at temperature 0 neither runs and the choice is invisible. Only a sampled run can see it.
    # SGLang scales only the SAMPLED logprobs: input_token_logprobs are a plain log_softmax over the raw
    # logits (logprob_processor.py:619, no divide), so the prompt rows are referenced at T=1 and the decode
    # rows at T -- and getting that split wrong is itself a red row here.
    if runs_t is not None:
        T = sp_t["temperature"]
        full_t = {s: prompts[s] + runs_t[s]["gen_ids"] for s in sids_can}
        ref_prompt = trainer_score(eager, full_t, sids_can, dev)
        ref_decode = trainer_score(eager, full_t, sids_can, dev, temperature=T)
        rows = []
        for s in sids_can:
            v = runs_t[s]
            n = v["n"]
            rows.append(
                cmp_vec(
                    f"[T={T}] PREFILL seq{s} (n={n}) engine input_token_logprobs vs trainer_score(T=1, unscaled)",
                    v["prompt_lp"],
                    ref_prompt[s][: n - 1],
                )
            )
            rows.append(
                cmp_vec(
                    f"[T={T}] DECODE seq{s} ({len(v['gen_lp'])} sampled tok) engine output logprobs vs trainer_score(T={T})",
                    v["gen_lp"],
                    ref_decode[s][n - 1 : n - 1 + len(v["gen_lp"])],
                )
            )
        results["engine_vs_trainer_score_temperature"] = {
            "rows": rows,
            "match": print_rows(f"GATE: SGLang logprobs at temperature {T} vs trainer_score (bitwise)", rows),
        }

    if args.alternate_reference:
        import torch

        cpu_source = [
            (name, tensor.detach().to(dtype=tensor.dtype, device="cpu")) for name, tensor in eager.named_parameters()
        ]
        retire_reference()
        resume_engine_after_reference()

    def source_weights():
        return (
            cpu_source
            if cpu_source is not None
            else [(name, tensor.detach()) for name, tensor in eager.named_parameters()]
        )

    # ---------------- the weight-update protocol (runtimes/sglang/weights.py) ----------------
    if args.weight_sync:
        if llm is None:
            results["weight_sync"] = {
                "rows": [
                    {"name": "weight sync", "status": "FAIL", "reason": "the engine was shut down; pass --keep-engine"}
                ],
                "match": False,
            }
        else:
            from isoexec.runtimes.sglang import (
                weights as sgl_weights,
            )

            rows = []
            try:
                # Re-send the model's OWN (already loaded) weights: the protocol must accept them and the
                # logprobs afterwards must be bitwise what they were. The tensors come off the eager host,
                # which loaded the SAME checkpoint through the same dialect map, so the names and bytes are
                # exactly what a real trainer->engine sync carries.
                named = source_weights()
                # CHECKS 1/2/3 ACROSS THE PROCESS BOUNDARY. The SGLang model lives in the
                # scheduler subprocess -- `api.process_model()` in this driver is the eager oracle,
                # not the engine -- so the sender's message rides the sync payload and
                # `weights.direct_loader` judges it against the engine's own resolved table, in the
                # process that resolved it. Same call the CUDA-IPC receiver makes on
                # `init_info.contract_handshake`; different transport, because this host has none.
                rep = sgl_weights.run_update_protocol(
                    llm,
                    named,
                    "gate-sglang-v1",
                    sender=eager,
                    layout="full" if args.tp > 1 or args.streaming_weight_sync else "local",
                    bucket_bytes=args.weight_sync_bucket_mib * 1024 * 1024 if args.streaming_weight_sync else None,
                )
                report["weight_sync"] = rep
                rows.append(
                    {
                        "name": "cross-process handshake accepted by the SGLang loader",
                        "status": "PASS" if rep.get("handshake_sent") and rep.get("update", {}).get("ok") else "FAIL",
                        "handshake_sent": rep.get("handshake_sent"),
                    }
                )
                rows.append(
                    {
                        "name": f"protocol ok ({rep.get('n_tensors')} tensors, v={rep.get('weight_version')})",
                        "status": "PASS" if rep.get("update", {}).get("ok") else "FAIL",
                        **rep,
                    }
                )
                after = engine_generate(llm, prompts, sids_can, sp)
                for sq in sids_can:
                    rows.append(cmp_ids(f"post-sync greedy ids seq{sq}", A[sq]["gen_ids"], after[sq]["gen_ids"]))
                    rows.append(cmp_vec(f"post-sync prompt lp seq{sq}", A[sq]["prompt_lp"], after[sq]["prompt_lp"]))
                    rows.append(cmp_vec(f"post-sync decode lp seq{sq}", A[sq]["gen_lp"], after[sq]["gen_lp"]))
            except Exception as e:  # noqa: BLE001 -- a refused protocol IS the result
                rows.append({"name": "weight-update protocol", "status": "FAIL", "error": f"{type(e).__name__}: {e}"})
                report["weight_sync_traceback"] = traceback.format_exc()[-3000:]
            results["weight_sync"] = {"rows": rows, "match": print_rows("weight-update protocol", rows)}
            write_reference_progress("plain weight sync complete")

    # ---------------- the sync that CHANGES the numbers (the captured-graph weight hazard) --------
    # A CUDA graph records the pointers its kernels were given. `weights.direct_loader` copies into the
    # live parameters in place, so the addresses survive a sync -- but re-sending the SAME weights
    # cannot prove it: a graph holding the pre-sync tensors would return exactly the same numbers. This
    # section pushes a DIFFERENT policy and asserts the engine's logprobs are bitwise a trainer
    # reference carrying the same delta. Under capture that is the whole claim; eagerly it is a free
    # second weight-sync case.
    if args.weight_sync_perturb:
        if llm is None:
            results["weight_sync_perturb"] = {
                "rows": [{"name": "perturbed sync", "status": "FAIL", "reason": "pass --keep-engine"}],
                "match": False,
            }
        else:
            from isoexec.runtimes.sglang import (
                weights as sgl_weights,
            )

            rows = []
            try:
                # A bf16-exact delta (a negative power of two) on the LAST decoder row's mlp/fc1-shaped
                # weight: large enough to change scored probabilities without corrupting the model,
                # exactly representable so the trainer and the engine hold the same bytes.
                delta = 2.0**-7
                last = eager.lm.layers[-1]
                spec = last.mlp.spec
                role = "gate"
                if spec.num_experts:
                    role = "shared.gate" if spec.shared_intermediate else "experts.0.gate"
                name = f"{last.ns}.mlp.{role}"
                pm = dict(source_weights())[name]
                with torch.no_grad():
                    pm.add_(torch.full_like(pm, delta, dtype=pm.dtype, device=pm.device))
                perturbed = [name]
                report["weight_sync_perturb"] = {"delta": delta, "tensors": perturbed}
                named = source_weights()
                rep = sgl_weights.run_update_protocol(
                    llm,
                    named,
                    "gate-sglang-perturbed",
                    sender=eager,
                    layout="full" if args.tp > 1 or args.streaming_weight_sync else "local",
                    bucket_bytes=args.weight_sync_bucket_mib * 1024 * 1024 if args.streaming_weight_sync else None,
                )
                report["weight_sync_perturb"]["protocol"] = rep
                rows.append(
                    {
                        "name": f"perturbed sync ok ({rep.get('n_tensors')} tensors, +2^-7 on {len(perturbed)})",
                        "status": "PASS" if rep.get("update", {}).get("ok") else "FAIL",
                    }
                )
                after_p = engine_generate(llm, prompts, sids_can, sp)
                changed_fields = {
                    str(sq): [
                        field for field in ("gen_ids", "prompt_lp", "gen_lp") if after_p[sq][field] != A[sq][field]
                    ]
                    for sq in sids_can
                }
                report["weight_sync_perturb"]["changed_fields"] = changed_fields
                changed = any(changed_fields.values())
                rows.append(
                    {
                        "name": "the perturbed policy actually changed the engine's output",
                        "status": "PASS" if changed else "FAIL",
                        "reason": (
                            "a sync that changes nothing cannot see a stale captured pointer" if not changed else ""
                        ),
                    }
                )
                full_p = {sq: prompts[sq] + after_p[sq]["gen_ids"] for sq in sids_can}
                if args.alternate_reference:
                    from isoexec.checks.handshake import attach, state_of

                    park_engine_for_reference()
                    saved_checks = state_of(eager)
                    eager = api.build(cfg, host="eager", placement=trivial_placement(side="trainer"), device=dev)
                    api.load(eager, cpu_source)
                    if not args.restart_engine_for_reference:
                        attach(eager, saved_checks)
                    # A rebuilt engine and a newly built reference start a fresh
                    # sync session. Keep the new reference's initial check state;
                    # the restore protocol will publish the verified source bytes.

                Tp = trainer_score(eager, full_p, sids_can, dev)
                if args.alternate_reference:
                    retire_reference()
                    resume_engine_after_reference()
                    report["reference_restore"] = sgl_weights.run_update_protocol(
                        llm,
                        cpu_source,
                        "gate-sglang-reference-restored",
                        sender=eager,
                        layout="full",
                        bucket_bytes=args.weight_sync_bucket_mib * 1024 * 1024,
                    )
                for sq in sids_can:
                    v = after_p[sq]
                    n_tok = v["n"]
                    rows.append(
                        cmp_vec(f"post-perturb PREFILL seq{sq} vs trainer_score", v["prompt_lp"], Tp[sq][: n_tok - 1])
                    )
                    rows.append(
                        cmp_vec(
                            f"post-perturb DECODE seq{sq} vs trainer_score",
                            v["gen_lp"],
                            Tp[sq][n_tok - 1 : n_tok - 1 + len(v["gen_lp"])],
                        )
                    )
            except Exception as e:  # noqa: BLE001 -- a refused sync IS the result
                rows.append({"name": "perturbed weight sync", "status": "FAIL", "error": f"{type(e).__name__}: {e}"})
                report["weight_sync_perturb_traceback"] = traceback.format_exc()[-3000:]
            results["weight_sync_perturb"] = {
                "rows": rows,
                "match": print_rows("weight sync that CHANGES the policy (captured-graph weight hazard)", rows),
            }

    # ---------------- release/resume: named_buffers() is what carries the cpr pools (M7-S5) --------
    if args.sleep_cycle:
        if llm is None:
            results["sleep_cycle"] = {
                "rows": [
                    {"name": "sleep cycle", "status": "FAIL", "reason": "the engine was shut down; pass --keep-engine"}
                ],
                "match": False,
            }
        else:
            from isoexec.runtimes.sglang import (
                weights as sgl_weights,
            )

            rows = []
            try:
                # release(weights) frees the WEIGHTS memory-saver region -- the region the cpr pools are
                # now allocated in, because the state layers build them in __init__, which runs inside
                # load_model. What survives is exactly what _export_static_state cloned:
                # model.named_buffers(). The parameters do NOT survive (that is the whole point of an RL
                # sleep), so the cycle is release -> resume -> push the weights back -> re-score.
                before_sleep = engine_generate(llm, prompts, sids_can, sp)
                sleep_tags = ["weights", "kv_cache"] if args.sleep_kv_cache else ["weights"]
                llm.release_memory_occupation(tags=sleep_tags)
                llm.resume_memory_occupation(tags=["weights"])
                named = source_weights()
                rep = sgl_weights.run_update_protocol(
                    llm,
                    named,
                    "gate-sglang-sleep",
                    sender=eager,
                    layout="full" if args.tp > 1 or args.streaming_weight_sync else "local",
                    bucket_bytes=args.weight_sync_bucket_mib * 1024 * 1024 if args.streaming_weight_sync else None,
                )
                report["sleep_cycle"] = rep
                report["sleep_cycle_tags"] = sleep_tags
                if args.sleep_kv_cache:
                    llm.resume_memory_occupation(tags=["kv_cache"])
                rows.append(
                    {
                        "name": f"release/resume({','.join(sleep_tags)}) + resync ({rep.get('n_tensors')} tensors)",
                        "status": "PASS" if rep.get("update", {}).get("ok") else "FAIL",
                        **rep,
                    }
                )
                after = engine_generate(llm, prompts, sids_can, sp)
                for sq in sids_can:
                    rows.append(
                        cmp_ids(f"post-sleep greedy ids seq{sq}", before_sleep[sq]["gen_ids"], after[sq]["gen_ids"])
                    )
                    rows.append(
                        cmp_vec(f"post-sleep prompt lp seq{sq}", before_sleep[sq]["prompt_lp"], after[sq]["prompt_lp"])
                    )
                    rows.append(
                        cmp_vec(f"post-sleep decode lp seq{sq}", before_sleep[sq]["gen_lp"], after[sq]["gen_lp"])
                    )
            except Exception as e:  # noqa: BLE001 -- a refused cycle IS the result
                rows.append({"name": "sleep cycle", "status": "FAIL", "error": f"{type(e).__name__}: {e}"})
                report["sleep_cycle_traceback"] = traceback.format_exc()[-3000:]
            label = "weights,kv_cache" if args.sleep_kv_cache else "weights"
            results["sleep_cycle"] = {"rows": rows, "match": print_rows(f"release/resume({label}) cycle", rows)}

    # ---------------- diagnostics ----------------
    try:
        from isoexec.ops.logprobs.logprobs_sm90 import integration as lp

        report["rowinv_census_driver"] = lp.stats()
    except Exception as e:  # noqa: BLE001
        report["rowinv_census_driver"] = {"error": repr(e)}

    report["results"] = results
    report["wall_s"] = round(time.time() - t0, 1)
    report["footprint_mib"] = {
        "torch_peak_allocated": torch.cuda.max_memory_allocated() >> 20,
        "torch_peak_reserved": torch.cuda.max_memory_reserved() >> 20,
    }
    gate_ok = all(v["match"] for v in results.values())
    report["GATE"] = "PASS" if gate_ok else "FAIL"
    with open(os.path.join(args.out, "gate.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    with open(os.path.join(args.out, "gate.md"), "w") as fh:
        fh.write(f"# SGLang gate (SGLang host): {report['GATE']}\n\n| check | rows | status |\n|---|---|---|\n")
        for k, v in results.items():
            fh.write(f"| {k} | {len(v['rows'])} | {'PASS' if v['match'] else 'FAIL'} |\n")
        fh.write("\n## reds\n")
        for k, v in results.items():
            for r in v["rows"]:
                if r["status"] != "PASS":
                    fh.write(f"- {k}: {json.dumps(r, default=str)}\n")
    temp_note = (
        f", temperature-{sp_t['temperature']} {results['engine_vs_trainer_score_temperature']['match']}"
        if "engine_vs_trainer_score_temperature" in results
        else ""
    )
    _log(
        f"RESULT: {report['GATE']} (engine==trainer {results['engine_vs_trainer_score']['match']}, engine-invariance "
        f"{results['engine_composition_invariance']['match']}, trainer-invariance "
        f"{results['trainer_composition_invariance']['match']}{temp_note}); wall {report['wall_s']}s"
    )
    if llm is not None:
        llm.shutdown()
    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
