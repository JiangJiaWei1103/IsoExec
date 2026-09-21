#!/usr/bin/env python
"""vLLM gate: the unified model under the vLLM host vs ``trainer_score`` on the eager host, BITWISE.

In-process vLLM (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) builds ``UnifiedModelVLLMWrapper`` for the tiny
checkpoint (``cudagraph_mode="NONE"`` unless ``--cudagraph``, TP=1, ``max_model_len=512``, small
``max_num_seqs``, an explicit
``kv_cache_memory_bytes`` so vLLM never memory-profiles on a shared GPU), serves the three M0 oracle
sequences (canonical tokens, lengths 37/64/129) as prompts with ``prompt_logprobs`` and a greedy decode
of ``--max-tokens`` tokens, in THREE batch-composition orders (all together canonical, all together
permuted, one request at a time) plus a chunk-boundary batch (prompt lengths 56/120 whose decodes cross
the CPR chunk boundaries at 64/128). Then the SAME process builds the M2 eager host (``trainer_score``)
and re-scores prompt+generated tokens (packed canonical, packed permuted, and one sequence per batch).

Asserted bitwise (never a tolerance): engine prompt logprobs == trainer_score; engine decode logprobs
== trainer_score at the same absolute positions; engine runs agree across compositions (greedy tokens
too); trainer batches agree across compositions. Every red row reports max|delta| and the first diverging
position. If vLLM refuses to start, the refusal is reported verbatim and the exit code is non-zero.

Run (alongside the production job -- starts only when >= --min-free-mib is free):
    source /mnt/local_store/isoexec-bringup/env.sh
    CUDA_VISIBLE_DEVICES=$(pick_gpu) $PY examples/validation/gate_vllm_engine.py \\
        --ckpt /mnt/local_store/isoexec-fixtures/tiny_qwen35_moe --out /mnt/local_store/isoexec-results/m5_moe
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

from isoexec.common.stack import positions_for_packed

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _has_checks(model) -> bool:
    """Whether ``attach`` ran on this model (it does at the end of every host's install)."""
    return getattr(model, "_isoexec_checks", None) is not None


def _log(msg: str) -> None:
    print(f"[gate-vllm] {msg}", flush=True)


def wait_for_gpu(min_free_mib: int, wait_s: int) -> int:
    import torch

    deadline = time.time() + wait_s
    while True:
        free, total = torch.cuda.mem_get_info()
        if free >> 20 >= min_free_mib or time.time() > deadline:
            _log(f"GPU free={free >> 20} MiB of {total >> 20} MiB (wanted >= {min_free_mib})")
            return free >> 20
        time.sleep(5)


# ------------------------------------------------------------------------------------------------------
# prompts: the oracle's canonical sequences (same generator, same ids) + chunk-boundary extras
# ------------------------------------------------------------------------------------------------------


def canonical_prompts(lengths, vocab, seed):
    from oracle_inputs import build_inputs

    seq_ids = list(range(len(lengths)))
    seqs, _mask, _pos = build_inputs(lengths, seq_ids, vocab, 0, seed, "cpu")
    return {sid: seqs[r, : lengths[r]].tolist() for r, sid in enumerate(seq_ids)}


# ------------------------------------------------------------------------------------------------------
# V5: the checkpoint is read ONCE, by shard(), inside the model's __init__
# ------------------------------------------------------------------------------------------------------


def count_checkpoint_reads():
    """Instrument every safetensors entry point and split the calls at the end of ``shard()``.

    Returns ``(counter, restore)``. ``counter`` accumulates
    ``{"during_shard": n, "after_shard": n, "before_shard": n}``: `shard()` is what loads this rank's
    weights, so calls made while it runs are the real load, and calls made after it are vLLM's default
    loader re-reading a checkpoint the model already holds -- which is exactly what the registered
    `isoexec` no-op loader exists to prevent. ``after_shard`` must be 0.

    In-process only: under `--tp > 1` or `VLLM_ENABLE_V1_MULTIPROCESSING=1` the model is built in a
    subprocess this counter cannot see, and the result is reported as `null` rather than as a zero.
    """
    import safetensors
    import safetensors.torch

    from isoexec.runtimes.vllm import wrapper as W

    counter = {"before_shard": 0, "during_shard": 0, "after_shard": 0, "phase": "before_shard", "names": []}

    def _tick(what):
        counter[counter["phase"]] += 1
        if len(counter["names"]) < 12:
            counter["names"].append(f"{counter['phase']}:{what}")

    # BOTH the library and vLLM's by-value copies: `weight_utils.py:26` does
    # `from safetensors.torch import load, load_file, safe_open`, so patching only the library would
    # leave vLLM's default loader invisible -- and vLLM's loader is the thing being measured.
    from vllm.model_executor.model_loader import weight_utils as _vwu

    sites = [
        (safetensors, "safe_open"),
        (safetensors.torch, "safe_open"),
        (safetensors.torch, "load_file"),
        (safetensors.torch, "load"),
        (_vwu, "safe_open"),
        (_vwu, "load_file"),
        (_vwu, "load"),
    ]
    originals = []
    for mod, attr in sites:
        fn = getattr(mod, attr, None)
        if fn is None:
            continue
        originals.append((mod, attr, fn))

        def _wrap(_fn=fn, _what=f"{mod.__name__}.{attr}"):
            def inner(*a, **k):
                _tick(_what)
                return _fn(*a, **k)

            return inner

        setattr(mod, attr, _wrap())

    orig_materialize = W.UnifiedModelVLLMWrapper._materialize

    def _materialize(self):
        counter["phase"] = "during_shard"
        try:
            return orig_materialize(self)
        finally:
            counter["phase"] = "after_shard"

    W.UnifiedModelVLLMWrapper._materialize = _materialize

    def restore():
        for mod, attr, fn in originals:
            setattr(mod, attr, fn)
        W.UnifiedModelVLLMWrapper._materialize = orig_materialize

    return counter, restore


def gdn_pool_facts(wrapper, llm):
    """V9: the cpr pool is a registered buffer built in __init__, and spec collection is idempotent.

    Three things, none of which a bitwise logprob comparison can see:

    * ``get_kv_cache_spec`` returns an EQUAL spec on a second call. vLLM calls it twice on a cudagraph
      startup (`v1/engine/core.py` once, `gpu_model_runner` again); with a pool built on first forward
      the two calls straddled an allocation.
    * every pool tensor is reachable through ``model.named_buffers()`` -- the only handle
      ``Worker.sleep``/``wake_up`` has. A plain attribute is invisible to it.
    * how many bytes the pool holds, per layer, which is what moved out of the KV budget and into the
      weight-memory delta when the allocation moved into ``__init__``.
    """
    vc = wrapper.vllm_config
    buf_ptrs = {t.data_ptr() for _n, t in wrapper.named_buffers()}
    layers = []
    spec_idempotent = True
    buffers_registered = True
    for st in wrapper.state_layers:
        a = st.get_kv_cache_spec(vc)
        b = st.get_kv_cache_spec(vc)
        same = a == b
        spec_idempotent = spec_idempotent and same
        missing = [n for n in st._pool_buffers if getattr(st._cc, n).data_ptr() not in buf_ptrs]
        st.assert_pool_buffers_current()
        buffers_registered = buffers_registered and not missing
        layers.append(
            {
                "prefix": st.prefix,
                "spec_equal_on_second_call": bool(same),
                "spec": str(a),
                "pool_mib": round(st.pool_bytes() / 2**20, 3),
                "slot_map_entries": int(st._cc.slot2row.numel()),
                "unregistered_pool_tensors": missing,
                "built_before_any_forward": bool(st._cc is not None),
            }
        )
    return {
        "spec_idempotent": spec_idempotent,
        "buffers_registered": buffers_registered,
        "total_pool_mib": round(sum(x["pool_mib"] for x in layers), 3),
        "layers": layers,
    }


# ------------------------------------------------------------------------------------------------------
# engine side
# ------------------------------------------------------------------------------------------------------


def engine_score_tokens(llm, prompts_by_sid, order, want_by_sid, *, max_tokens: int, seed: int):
    """Score EXACTLY the given tokens at every decode step, via ``SamplingParams.logprob_token_ids``.

    M7 V14. ``logprob_token_ids`` (wheel ``sampling_params.py:278``) names a set of token ids whose
    logprobs the sampler returns at every step, in addition to the sampled one; with ``logprobs``
    unset, ``num_logprobs`` becomes ``len(logprob_token_ids)`` (``:694-702``). It is a per-REQUEST
    set, not a per-position one, so the request carries the whole token list and each step is read
    at the token that step is supposed to have.

    What it replaces: ``logprobs=1``, which returns the top-1 plus the sampled token -- and therefore
    only answers "what was the logprob of the token the engine chose". This answers "what is the
    logprob of the token the TRAINER has", which is the question the gate is actually asking, and it
    stops being the same question the moment the run is not greedy.

    What it does NOT replace: ``prompt_logprobs``. The field is on the SAMPLE path only
    (``num_logprobs``), so the prefill half of the gate still asks for ``prompt_logprobs=1``.

    THE CAP: ``MAX_LOGPROB_TOKEN_IDS = 128`` (``sampling_params.py:30-32``, "must match the
    per-request row width allocated by the sampler's ``LogprobTokenIdsState``"), enforced at
    ``:742-750``. A longer decode has to be scored in batches of at most that many ids; this gate
    decodes 16 and refuses rather than silently truncating.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS

    order = list(order)
    per_request = []
    for sid in order:
        want = list(want_by_sid[sid])
        if len(want) > MAX_LOGPROB_TOKEN_IDS:
            raise RuntimeError(
                f"seq{sid}: {len(want)} tokens to score exceeds SamplingParams.MAX_LOGPROB_TOKEN_IDS "
                f"({MAX_LOGPROB_TOKEN_IDS}); batch the token list"
            )
        per_request.append(
            SamplingParams(
                max_tokens=max_tokens,
                temperature=0.0,
                seed=seed,
                # deliberately NO `logprobs=`: `num_logprobs` then derives from this list, so the
                # sampler returns these ids and nothing else it was not asked for.
                logprob_token_ids=sorted(set(want)),
            )
        )
    outs = llm.generate(
        [TokensPrompt(prompt_token_ids=prompts_by_sid[s]) for s in order],
        sampling_params=per_request,
        use_tqdm=False,
    )
    got = {}
    for sid, out in zip(order, outs):
        comp = out.outputs[0]
        gen_ids = list(comp.token_ids)
        want = list(want_by_sid[sid])
        scored = []
        for j, tok in enumerate(want[: len(gen_ids)]):
            d = comp.logprobs[j]
            if tok not in d:
                raise RuntimeError(
                    f"seq{sid}: logprob_token_ids did not return token {tok} at step {j}; got {sorted(d)[:8]}"
                )
            scored.append(float(d[tok].logprob))
        got[sid] = {
            "gen_ids": gen_ids,
            "scored_lp": scored,
            "scored_ids": want[: len(gen_ids)],
            "n": len(prompts_by_sid[sid]),
        }
    return got


def cudagraph_capture_sizes(llm) -> list[int]:
    """The batch sizes vLLM captured a decode graph for, read off the RESOLVED compilation config.

    ``VllmConfig.__post_init__`` fills ``cudagraph_capture_sizes`` in from ``max_num_seqs`` and the
    capture budget, so what we asked for and what was captured are different lists; this is the
    second one, which is what a decode batch is padded against.
    """
    return list(llm.llm_engine.vllm_config.compilation_config.cudagraph_capture_sizes or ())


def padded_decode_size(capture_sizes: list[int], batch: int) -> int | None:
    """The captured size a pure-decode batch of ``batch`` rows replays at, or ``None`` for eager.

    One decode token per row, so the batch size IS the token count vLLM pads.
    """
    bigger = [n for n in sorted(capture_sizes) if n >= batch]
    return bigger[0] if bigger else None


def engine_generate(llm, prompts_by_sid, order, sp, *, one_at_a_time=False, require_full_prompt_logprobs=True):
    """Returns {sid: {"prompt_lp": [...], "prompt_lp_at": [...], "gen_ids": [...], "gen_lp": [...]}}.

    ``prompt_lp_at`` are the ABSOLUTE prompt positions the returned logprobs belong to -- normally
    ``1..n-1``, every one of them, and ``require_full_prompt_logprobs`` (the default) refuses anything
    less. It is relaxed for exactly one case: a request that READS the prefix cache. vLLM does not
    recompute a cached prefix, so it has no logits for it and returns ``None`` at those positions
    (``sampling_params.py:481-485`` is where it normally avoids the situation by refusing to read the
    cache at all when prompt logprobs are asked for). The positions it DOES return are still the
    contract's logprobs and are still compared bitwise; the ones it does not are the ones the case is
    about.
    """
    from vllm.inputs import TokensPrompt

    def run(batch_sids):
        outs = llm.generate(
            [TokensPrompt(prompt_token_ids=prompts_by_sid[s]) for s in batch_sids], sampling_params=sp, use_tqdm=False
        )
        got = {}
        for sid, o in zip(batch_sids, outs):
            prompt = prompts_by_sid[sid]
            pl = o.prompt_logprobs
            plp, plp_at = [], []
            for i in range(1, len(prompt)):
                d = pl[i] if pl is not None and i < len(pl) else None
                if d is None or prompt[i] not in d:
                    if require_full_prompt_logprobs:
                        raise RuntimeError(f"seq{sid}: prompt_logprobs missing the actual token at {i}")
                    continue
                plp.append(float(d[prompt[i]].logprob))
                plp_at.append(i)
            comp = o.outputs[0]
            gen_ids = list(comp.token_ids)
            glp = []
            for j, tok in enumerate(gen_ids):
                d = comp.logprobs[j]
                if tok not in d:
                    raise RuntimeError(f"seq{sid}: sampled logprobs missing the sampled token at step {j}")
                glp.append(float(d[tok].logprob))
            got[sid] = {
                "prompt_lp": plp,
                "prompt_lp_at": plp_at,
                "gen_ids": gen_ids,
                "gen_lp": glp,
                "n": len(prompt),
                # vLLM's own count of prompt tokens served from the prefix cache. It is what makes the
                # hit-vs-miss case non-vacuous: a "hit" run that cached nothing is the miss run again.
                "num_cached_tokens": int(o.num_cached_tokens or 0),
            }
        return got

    if one_at_a_time:
        out = {}
        for s in order:
            out.update(run([s]))
        return out
    return run(list(order))


# ------------------------------------------------------------------------------------------------------
# trainer_score (eager host) side
# ------------------------------------------------------------------------------------------------------


def roll_targets(target, cu):
    import torch

    cu = cu.to(torch.long)
    T = int(cu[-1])
    pos = torch.arange(T, device=target.device)
    seq_idx = torch.searchsorted(cu[1:], pos, right=True)
    off = pos - cu[seq_idx]
    lens = cu[1:] - cu[:-1]
    nxt = torch.remainder(off + 1, lens[seq_idx])
    return target[cu[seq_idx] + nxt]


def trainer_score(model, full_by_sid, order, dev, *, temperature: float = 1.0):
    """Pack ``order``'s sequences (prompt+generated) and score; returns {sid: fp32 tensor [L-1]}.

    ``temperature`` is the divide the contract applies BEFORE the log-softmax (A25). It stays 1.0 for
    every greedy comparison; ``gate_sglang_engine``'s temperature!=1 case passes the engine's temperature so
    the reference runs the same chain the engine's sampler does."""
    import torch

    from isoexec.common import make_sequence_context

    ids = torch.tensor([t for s in order for t in full_by_sid[s]], dtype=torch.long, device=dev)
    lens = [len(full_by_sid[s]) for s in order]
    cu = torch.tensor([0] + list(__import__("itertools").accumulate(lens)), dtype=torch.int32, device=dev)
    positions = positions_for_packed(model.positions_fn, ids, cu)
    seq = make_sequence_context(positions, cu, max_q=max(lens))
    targets = roll_targets(ids, cu)
    with torch.no_grad():
        h = model.embed_input_ids(ids)
        out = model.forward(h, seq, aux={})
        logits = model.compute_logits(out.hidden)
        lp = model.compute_logprobs(logits, targets, temperature)
    torch.cuda.synchronize()
    res = {}
    cu_l = cu.tolist()
    for k, s in enumerate(order):
        res[s] = lp[cu_l[k] : cu_l[k + 1] - 1].detach().float().cpu().clone()
    return res


# ------------------------------------------------------------------------------------------------------
# diagnostic: per-layer stage outputs, engine decode rows vs trainer rows at the same absolute position
# ------------------------------------------------------------------------------------------------------


def diagnose_layers(wrapper, llm, eager, prompt, sp, dev, gen_ids_expected=None):
    """Serve ``prompt`` alone with stage-boundary tracing on the ENGINE model, score prompt+generated on
    the trainer with the same tracing, and report the first (position, stage) whose bits differ."""
    import torch
    from vllm.inputs import TokensPrompt

    from isoexec.common import make_sequence_context
    from isoexec.runtimes.vllm.bindings import (
        collapse_mrope_positions,
    )

    def arm(model, sink):
        for li, layer in enumerate(model.lm.layers):

            def trace(name, t, li=li):
                sink[f"layer{li}.{name}"] = t.detach().float().cpu()

            layer.trace = trace

    def disarm(model):
        for layer in model.lm.layers:
            layer.trace = None

    calls = []
    cur = {}
    arm(wrapper.core_model, cur)
    orig = wrapper.forward

    def fwd(*a, **k):
        cur.clear()
        pos = k.get("positions") if "positions" in k else a[1]
        out = orig(*a, **k)
        calls.append(
            {
                "positions": collapse_mrope_positions(pos, check=False).detach().cpu().clone(),
                "stages": dict(cur),
                "hidden": out.detach().float().cpu(),
            }
        )
        return out

    wrapper.forward = fwd
    try:
        outs = llm.generate([TokensPrompt(prompt_token_ids=prompt)], sampling_params=sp, use_tqdm=False)
    finally:
        wrapper.forward = orig
        disarm(wrapper.core_model)
    gen = list(outs[0].outputs[0].token_ids)
    full = prompt + gen
    # trainer: whole sequence, traced
    tr = {}
    arm(eager, tr)
    ids = torch.tensor(full, dtype=torch.long, device=dev)
    cu = torch.tensor([0, len(full)], dtype=torch.int32, device=dev)
    seq = make_sequence_context(positions_for_packed(eager.positions_fn, ids, cu), cu, max_q=len(full))
    with torch.no_grad():
        h = eager.embed_input_ids(ids)
        out = eager.forward(h, seq, aux={})
    disarm(eager)
    tr_hidden = out.hidden.detach().float().cpu()
    # engine rows by position
    rows = []
    for c in calls:
        for r, p in enumerate(c["positions"].tolist()):
            if p >= len(full):
                continue
            rows.append((p, r, c))
    rows.sort(key=lambda x: x[0])
    stage_order = ["attn.pre_norm", "attn.sublayer", "mlp.pre_norm", "mlp.sublayer", "out"]
    first = None
    per_pos = []
    seen = set()
    for p, r, c in rows:
        if p in seen:
            continue
        seen.add(p)
        bad = None
        for li in range(len(eager.lm.layers)):
            for st in stage_order:
                key = f"layer{li}.{st}"
                if key not in c["stages"] or key not in tr:
                    continue
                a, b = c["stages"][key][r], tr[key][p]
                if a.shape != b.shape or not torch.equal(a, b):
                    bad = (key, float((a - b).abs().max()) if a.shape == b.shape else None)
                    break
            if bad:
                break
        if bad is None and not torch.equal(c["hidden"][r], tr_hidden[p]):
            bad = ("final_norm", float((c["hidden"][r] - tr_hidden[p]).abs().max()))
        per_pos.append(
            {
                "position": p,
                "first_bad_stage": bad[0] if bad else None,
                "max_abs_diff": bad[1] if bad else 0.0,
                "forward_T": int(c["positions"].numel()),
            }
        )
        if bad and first is None:
            first = per_pos[-1]
    return {
        "n": len(prompt),
        "gen_ids": gen,
        "gen_matches_main_run": (gen_ids_expected is None or gen == list(gen_ids_expected)),
        "first_divergence": first,
        "positions": per_pos,
    }


# ------------------------------------------------------------------------------------------------------
# comparisons (bitwise; report max|delta| + first diverging position for reds)
# ------------------------------------------------------------------------------------------------------


def cmp_vec(name, a, b):
    """``a``/``b``: fp32 tensors or float lists. Returns a row dict."""
    import torch

    ta = torch.as_tensor(a, dtype=torch.float32).cpu()
    tb = torch.as_tensor(b, dtype=torch.float32).cpu()
    row = {"name": name, "n_a": int(ta.numel()), "n_b": int(tb.numel())}
    if ta.numel() != tb.numel():
        row.update(status="FAIL", reason="length mismatch")
        return row
    eq = (ta.view(torch.int32) == tb.view(torch.int32)) & torch.isfinite(ta) & torch.isfinite(tb)
    if bool(eq.all()):
        row.update(status="PASS", max_abs_diff=0.0, n_diff=0)
        return row
    d = (ta - tb).abs()
    first = int((~eq).nonzero()[0])
    row.update(
        status="FAIL",
        max_abs_diff=float(d.max()),
        n_diff=int((~eq).sum()),
        first_diverging_position=first,
        a_at_first=float(ta[first]),
        b_at_first=float(tb[first]),
    )
    return row


def cmp_ids(name, a, b):
    ok = list(a) == list(b)
    row = {"name": name, "status": "PASS" if ok else "FAIL"}
    if not ok:
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        row.update(first_diverging_position=first, a=list(a), b=list(b))
    return row


def print_rows(title, rows):
    ok = all(r["status"] == "PASS" for r in rows)
    print(f"\n== {title}: {'PASS' if ok else 'FAIL'}")
    for r in rows:
        extra = ""
        if r["status"] != "PASS":
            extra = "  " + " ".join(f"{k}={v}" for k, v in r.items() if k not in ("name", "status"))
        print(f"  {r['status']:<5} {r['name']:<60}{extra}")
    return ok


# ------------------------------------------------------------------------------------------------------
# cross-lane probe: the temperature divide's spelling
# ------------------------------------------------------------------------------------------------------


def temperature_divide_spelling(model, full_by_sid, order, dev, T: float) -> dict:
    """Cross-lane probe (from the SGLang track, commit 56414b4): is ``x / <python float>`` bitwise
    ``x / <[rows,1] fp32 tensor>`` on this GPU, for THIS model's real logits?

    torch lowers a tensor-by-scalar divide to a multiply by the reciprocal; a tensor-by-tensor divide
    is a true divide, and on CUDA the two are not bitwise equal (on CPU they happen to be, which is why
    no CPU test can catch it). The trainer chain divides by a Python float
    (``runtimes/eager/host.log_softmax_rowinv:624-625``); SGLang's sampler and vLLM's
    ``Sampler.apply_temperature`` (``v1/sample/sampler.py:237``, ``logits.div_(temp.unsqueeze(1))``)
    both divide by a ``[B,1]`` tensor.

    Measured on the packed fp32 logits, through the SAME ``rowinv_sampled_logprobs`` in both arms, so
    the only difference between them is the spelling of the divide. REPORTED, never gated: the fix is
    the SGLang branch's ``common.stack.temperature_divide`` and arrives here on the rebase.
    """
    import itertools

    import torch

    from isoexec.common import make_sequence_context

    ids = torch.tensor([t for s in order for t in full_by_sid[s]], dtype=torch.long, device=dev)
    lens = [len(full_by_sid[s]) for s in order]
    cu = torch.tensor([0] + list(itertools.accumulate(lens)), dtype=torch.int32, device=dev)
    positions = positions_for_packed(model.positions_fn, ids, cu)
    seq = make_sequence_context(positions, cu, max_q=max(lens))
    targets = roll_targets(ids, cu)
    with torch.no_grad():
        h = model.embed_input_ids(ids)
        out = model.forward(h, seq, aux={})
        logits = model.compute_logits(out.hidden)
        # Arm A is the trainer chain exactly as `trainer_score` runs it: `compute_logprobs(.., T)`,
        # whose `log_softmax_rowinv` does `logits_fp32 / temperature` with a Python float.
        # Arm B divides FIRST, by a [rows,1] fp32 tensor -- the engines' spelling -- and then asks for
        # temperature 1.0, at which `log_softmax_rowinv` skips its own divide. Everything downstream of
        # the divide is byte-identical between the arms.
        a = model.compute_logprobs(logits, targets, T)
        tvec = torch.full((logits.shape[0], 1), T, dtype=torch.float32, device=logits.device)
        b = model.compute_logprobs(logits.float() / tvec, targets, 1.0)
    torch.cuda.synchronize()
    n_diff = int((a != b).sum().item())
    return {
        "temperature": T,
        "rows": int(a.numel()),
        "n_diff": n_diff,
        "max_abs_diff": float((a - b).abs().max().item()) if a.numel() else 0.0,
        "bitwise_equal": n_diff == 0,
    }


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
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.05)
    ap.add_argument(
        "--kv-cache-memory-mib",
        type=int,
        default=256,
        help="explicit KV budget (skips vLLM's memory profiling); 0 = profile",
    )
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument(
        "--sequential-reference",
        action="store_true",
        help="shut down the TP>1 engine after recording its outputs, before loading the TP=1 reference",
    )
    ap.add_argument(
        "--cudagraph",
        action="store_true",
        help="run the engine arm under CUDA graphs (the production config: CompilationMode.NONE + "
        "FULL_DECODE_ONLY). This is the C2-a replay-vs-eager measurement: every bitwise assertion in "
        "this gate is then made against a REPLAYED decode, and the profile's graph_replay claim names "
        "this invocation.",
    )
    ap.add_argument("--cudagraph-mode", default="FULL_DECODE_ONLY")
    ap.add_argument(
        "--prefix-caching",
        action="store_true",
        help="L3 case (a), PREFIX-CACHE HIT vs MISS: build the engine with enable_prefix_caching=True "
        "and run the canonical prompts a SECOND time. Every prompt token of the second run is served "
        "from cached blocks (asserted through vLLM's own num_cached_tokens), and both runs are "
        "asserted bitwise against trainer_score. On a hybrid checkpoint this also asks for vLLM's "
        "align mamba lattice, which requires chunked prefill, so chunked prefill is turned on with it.",
    )
    ap.add_argument(
        "--chunked-prefill-tokens",
        type=int,
        default=0,
        help="L3 case (b), CHUNKED PREFILL vs WHOLE: enable chunked prefill and cap "
        "max_num_batched_tokens at this many, so the longest prompt's prefill is split across "
        "scheduler steps. 0 = whole-prompt prefill (the default arm). Pass ceil(max prompt / 3) for "
        "the three-chunk arm; the whole arm is this gate with the flag absent, and the two arms are "
        "compared transitively -- each is asserted bitwise against the same trainer_score.",
    )
    ap.add_argument(
        "--decode-padding-batches",
        default="",
        help="L3 case (c), DECODE UNDER FULL_DECODE_ONLY AT TWO PADDINGS: comma-separated batch "
        "sizes (e.g. 3,5). Each is generated as its own batch and asserted bitwise against "
        "trainer_score. Meaningful only with --cudagraph: the sizes must land on DIFFERENT "
        "cudagraph_capture_sizes, which the report records per batch.",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="the temperature!=1 case (cross-lane, from the SGLang track). Runs one SAMPLED batch at "
        "this temperature. vLLM returns PRE-temperature logprobs under logprobs_mode='raw_logprobs' "
        "(v1/sample/sampler.py:85-89 computes them before apply_temperature), so both the prompt and "
        "the decode rows are asserted against trainer_score at T=1; the row against trainer_score(T) is "
        "recorded as evidence of that, not gated. Also probes the python-float vs [rows,1]-tensor "
        "spelling of the divide itself. 0 or 1.0 disables the case.",
    )
    ap.add_argument(
        "--diagnose-sid",
        type=int,
        action="append",
        default=[],
        help="per-layer stage diagnosis for these sequence ids (after the main runs)",
    )
    ap.add_argument(
        "--tp",
        type=int,
        default=1,
        help="tensor_parallel_size (TP>1: vLLM mp executor, one worker per visible GPU; the trainer_score reference stays TP=1 in the driver)",
    )
    args = ap.parse_args()
    if args.sequential_reference and (args.tp <= 1 or args.diagnose_sid):
        ap.error("--sequential-reference requires --tp > 1 and no --diagnose-sid")
    if os.path.abspath(args.out).startswith("/home/ray/default"):
        print("REFUSAL: artifacts must not be written under /home/ray/default", file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)

    # The reference host's flag set BEFORE vLLM/isoexec import (import-time readers: fla shim, VLLM_BATCH_INVARIANT).
    from isoexec.runtimes.eager.host import apply_trainer_env

    applied = apply_trainer_env(args.ckpt)
    os.environ["ISOEXEC_ISOEXEC"] = "1"
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_USE_RAY_V2_EXECUTOR_BACKEND", "0")
    # The manifest's engine half still names the bridge's fused kernels for rope / the rms and
    # gated-out norms / the O2 router / the grouped-GEMM experts, none of which were wired onto the
    # unified path -- so FIRST_FORWARD reads red until that parity work lands. Warn-only keeps the
    # bitwise rows runnable; the verdicts are printed and written to gate.json, never hidden.

    import torch

    if not torch.cuda.is_available():
        print("REFUSAL: needs a GPU", file=sys.stderr)
        return 2
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    free_mib = wait_for_gpu(args.min_free_mib, args.wait_s)
    if free_mib < args.min_free_mib:
        print(
            f"REFUSAL: only {free_mib} MiB free after {args.wait_s}s (need {args.min_free_mib}); not raising pressure on the shared GPU",
            file=sys.stderr,
        )
        return 3
    t0 = time.time()

    from isoexec import api
    from isoexec.runtimes.vllm.wrapper import (
        find_inprocess_model,
        model_config_for,
    )

    # the SAME ModelConfig the engine wrapper builds (incl. the unpadded-vocab compare rule for real checkpoints)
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
        "prompts": {str(s): {"len": len(p), "sha_head": p[:4]} for s, p in prompts.items()},
        "env_applied": {
            k: v
            for k, v in applied.items()
            if k.startswith("ISOEXEC_GDN") or k in ("VLLM_BATCH_INVARIANT", "ISOEXEC_MM_CUBLASLT")
        },
        "args": vars(args),
    }
    results = {}

    # ---------------- engine ----------------
    kwargs = dict(
        model=args.ckpt,
        tokenizer=args.ckpt,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",
        seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=args.max_num_seqs,
        trust_remote_code=True,
        disable_log_stats=True,
    )
    if args.kv_cache_memory_mib > 0:
        kwargs["kv_cache_memory_bytes"] = args.kv_cache_memory_mib << 20
    if args.tp > 1:
        kwargs["distributed_executor_backend"] = "mp"  # one worker process per GPU; the EngineCore stays in-process
    if args.cudagraph:
        # `cudagraph_num_of_warmups=1` is load-bearing rather than hygiene: pik's admission gates
        # refuse to admit under stream capture (a bit-compare needs a host sync), so without one
        # eager pass per captured shape the capture freezes the FALLBACK path in. (The autofuse
        # SiteDispatcher had the same constraint; v4 M1 deleted it, and pik's gates alone still
        # make the warmup necessary.) The fallback is the reference the admitted kernel is
        # bitwise-equal to, so this cannot move bits -- it decides whether the graph is worth
        # anything. `mode` and `cudagraph_mode` are `api.register("vllm")`'s, which is where
        # the PRODUCTION capture posture lives (CompilationMode.NONE + FULL_DECODE_ONLY).
        kwargs["compilation_config"] = {"cudagraph_num_of_warmups": 1}
    # L3 (a) and (b): the two admitted features, expressed as engine configuration. Prefix caching
    # over a hybrid checkpoint asks for vLLM's `align` mamba lattice, and vLLM asserts chunked prefill
    # for align (models/config.py:370-372), so the flag turns both on; `install_refusals` refuses the
    # combination that does not resolve there rather than silently correcting it.
    chunked_tokens = int(args.chunked_prefill_tokens)
    chunked = chunked_tokens > 0 or args.prefix_caching
    if chunked_tokens > 0:
        kwargs["max_num_batched_tokens"] = chunked_tokens
    kwargs.update(
        api.register(
            "vllm",
            cfg=cfg,
            model=args.ckpt,
            engine_kwargs=kwargs,
            enable_prefix_caching=args.prefix_caching,
            enable_chunked_prefill=chunked,
            cudagraph_mode=args.cudagraph_mode if args.cudagraph else "NONE",
        )
    )
    report["engine_kwargs"] = {k: str(v) for k, v in kwargs.items()}
    report["capture"] = {"on": bool(args.cudagraph), "mode": args.cudagraph_mode if args.cudagraph else "NONE"}
    report["l3_config"] = {
        "prefix_caching": bool(args.prefix_caching),
        "chunked_prefill": chunked,
        "max_num_batched_tokens": kwargs["max_num_batched_tokens"],
        "longest_prompt": max(len(p) for p in prompts.values()),
        "mamba_cache_mode": kwargs.get("mamba_cache_mode"),
        "decode_padding_batches": args.decode_padding_batches,
    }
    # V5: prove the registered `isoexec` no-op loader is doing its job -- no safetensors read after shard().
    _inprocess_build = args.tp == 1 and os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
    _ckpt_reads, _restore_reads = count_checkpoint_reads() if _inprocess_build else (None, lambda: None)
    try:
        from vllm import LLM, SamplingParams

        llm = LLM(**kwargs)
    except Exception as e:  # noqa: BLE001 -- the refusal IS the result
        report["engine_start"] = {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-4000:],
        }
        _log(f"vLLM REFUSED to start: {type(e).__name__}: {e}")
        report["GATE"] = "FAIL (engine did not start)"
        with open(os.path.join(args.out, "gate.json"), "w") as fh:
            json.dump(report, fh, indent=1, default=str)
        return 4
    _restore_reads()
    if _ckpt_reads is not None:
        report["checkpoint_reads"] = {k: v for k, v in _ckpt_reads.items() if k != "phase"}
        _log(
            f"checkpoint reads: during shard()={_ckpt_reads['during_shard']} "
            f"AFTER shard()={_ckpt_reads['after_shard']} (must be 0) before={_ckpt_reads['before_shard']}"
        )
        if _ckpt_reads["after_shard"] != 0:
            report["checkpoint_reads"]["VERDICT"] = "FAIL"
            _log(f"  offenders: {_ckpt_reads['names']}")
        else:
            report["checkpoint_reads"]["VERDICT"] = "PASS"
    else:
        report["checkpoint_reads"] = None  # model built in a subprocess; not observable from here
    wrapper = find_inprocess_model(llm)  # None under the mp executor (workers are subprocesses)
    if wrapper is not None and len(wrapper.state_layers):
        report["gdn_pool"] = gdn_pool_facts(wrapper, llm)
        _log(
            f"GDN pool: {report['gdn_pool']['total_pool_mib']} MiB over {len(wrapper.state_layers)} layer(s); "
            f"spec idempotent {report['gdn_pool']['spec_idempotent']}; "
            f"buffers registered {report['gdn_pool']['buffers_registered']}"
        )
    else:
        report["gdn_pool"] = None
    report["engine_start"] = {
        "ok": True,
        "wall_s": round(time.time() - t0, 1),
        "alloc_mib": torch.cuda.memory_allocated() >> 20,
        "tp": args.tp,
    }
    report["wrapper"] = wrapper.describe() if wrapper is not None else None
    _log(
        f"engine up in {time.time() - t0:.1f}s; wrapper={'found (in-process)' if wrapper else 'in worker subprocesses'}; alloc={torch.cuda.memory_allocated() >> 20} MiB"
    )

    sp = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, prompt_logprobs=1, logprobs=1, seed=args.seed)
    runs = {}
    runs["A_canonical_batched"] = engine_generate(llm, prompts, sids_can, sp)
    runs["B_permuted_batched"] = engine_generate(llm, prompts, list(reversed(sids_can)), sp)
    runs["C_one_at_a_time"] = engine_generate(llm, prompts, sids_can, sp, one_at_a_time=True)
    if sids_extra:
        runs["D_chunk_boundary"] = engine_generate(llm, prompts, sids_extra + sids_can[:1], sp)

    # ---------------- L3: the admitted-feature cases (M7 V11 / V12) ----------------
    # Each is a SEPARATE engine run kept out of `runs` (whose members are cross-compared for
    # batch-composition invariance at one fixed batch of prompts) and asserted on its own against a
    # trainer_score reference built from its OWN generated ids, below.
    l3_runs: dict[str, dict] = {}
    if args.prefix_caching:
        # (a) HIT vs MISS. The canonical prompts have just been served three times, so every full
        # block of every one of them is in the cache; this fourth run is the hit. Same prompts, same
        # order, same greedy sampling -- the only difference is where the KV came from.
        #
        # NO `prompt_logprobs` on this request, and that is the whole reason runs A..D were all
        # misses: `SamplingParams.__post_init__` sets `skip_reading_prefix_cache` to
        # `prompt_logprobs is not None` (sampling_params.py:481-485), so ANY request asking for
        # prompt logprobs declines the cache -- silently, and it is why the first attempt at this
        # case measured `num_cached_tokens == 0` on every sequence while looking green.
        #
        # Setting `skip_reading_prefix_cache=False` back to False alongside `prompt_logprobs=1` DOES
        # make vLLM read the cache, and then crashes it: the prompt-logprobs tensors carry filler ids
        # for the positions it did not recompute, and the detokenizer raises `OverflowError: out of
        # range integral type conversion attempted` (`v1/engine/logprobs.py:147` ->
        # `tokenizers/detokenizer_utils.py:100`). Measured on the pinned wheel; reported, not worked
        # around. So the hit run asks for the decode logprobs only -- which is the half that reads
        # the REUSED pages through the block table, and therefore the half this case is about.
        sp_hit = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, logprobs=1, seed=args.seed)
        l3_runs["E_prefix_cache_hit"] = engine_generate(
            llm, prompts, sids_can, sp_hit, require_full_prompt_logprobs=False
        )
    pad_batches = [int(x) for x in args.decode_padding_batches.split(",") if x.strip()]
    all_pad_sids = sids_can + sids_extra
    for k in pad_batches:
        if k > len(all_pad_sids):
            raise SystemExit(f"--decode-padding-batches asks for {k} sequences; only {len(all_pad_sids)} exist")
        # (c) TWO PADDINGS. Under FULL_DECODE_ONLY a pure-decode batch of k rows is padded up to the
        # next captured size and replayed; two k's that land on different captured sizes replay
        # different graphs over the same rows.
        l3_runs[f"F_decode_pad{k}"] = engine_generate(llm, prompts, all_pad_sids[:k], sp)
    if l3_runs:
        report["l3_runs"] = {
            name: {
                str(s): {
                    "n": v["n"],
                    "gen_ids": v["gen_ids"],
                    "gen_lp": v["gen_lp"],
                    "prompt_lp_head": v["prompt_lp"][:4],
                    "num_cached_tokens": v["num_cached_tokens"],
                }
                for s, v in r.items()
            }
            for name, r in l3_runs.items()
        }
    # V14: score exactly the trainer's tokens instead of the engine's top-1. The tokens to score are
    # run A's greedy ids, which is what `trainer_score` is asked for below -- so this run answers the
    # gate's question directly rather than by way of "the engine happened to sample what we wanted".
    g_run = engine_score_tokens(
        llm,
        prompts,
        sids_can,
        {s: runs["A_canonical_batched"][s]["gen_ids"] for s in sids_can},
        max_tokens=args.max_tokens,
        seed=args.seed,
    )
    report["engine_run_scored_tokens"] = {
        str(s): {"gen_ids": v["gen_ids"], "scored_ids": v["scored_ids"], "scored_lp": v["scored_lp"]}
        for s, v in g_run.items()
    }
    report["cudagraph_capture_sizes"] = cudagraph_capture_sizes(llm)
    report["decode_padding"] = {
        f"F_decode_pad{k}": padded_decode_size(report["cudagraph_capture_sizes"], k) for k in pad_batches
    }

    # The temperature!=1 case is a SAMPLED run, so its generated ids are its own; it is kept out of
    # `runs` (whose members are cross-compared for batch-composition invariance at fixed greedy ids)
    # and scored against its own trainer reference below.
    T_case = float(args.temperature) if args.temperature and float(args.temperature) != 1.0 else None
    runs_t = None
    if T_case is not None:
        sp_t = SamplingParams(
            max_tokens=args.max_tokens, temperature=T_case, prompt_logprobs=1, logprobs=1, seed=args.seed
        )
        runs_t = engine_generate(llm, prompts, sids_can, sp_t)
        report["engine_run_temperature"] = {
            "temperature": T_case,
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
    torch.cuda.synchronize()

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

    if args.sequential_reference:
        # All engine outputs and capture evidence above are ordinary CPU values. Release
        # the owned executor before loading the full reference for large checkpoints.
        llm.llm_engine.engine_core.shutdown()
        del llm
        torch.cuda.empty_cache()
        report["reference_schedule"] = "engine outputs recorded; engine shut down; TP=1 reference loaded"
        _log("engine shut down before loading the sequential TP=1 reference")
    else:
        report["reference_schedule"] = "engine and TP=1 reference coexist"

    # ---------------- trainer_score (eager host, same process) ----------------
    from isoexec.runtimes.eager.host import (
        install_trainer_kernels,
    )
    from isoexec.runtimes.parallel import trivial_placement

    install_trainer_kernels(args.ckpt)  # idempotent (the in-process wrapper already ran it at TP=1)
    weights_path = os.path.join(args.ckpt, "model.safetensors")
    if not os.path.exists(weights_path):
        weights_path = args.ckpt  # sharded checkpoint: the host loads every shard in the directory
    t_e = time.time()
    eager = api.build(
        cfg, host="eager", placement=trivial_placement(side="trainer"), checkpoint=weights_path, device=dev
    )
    _log(f"trainer_score reference (eager host, TP=1) built in {time.time() - t_e:.1f}s: {eager.load_report}")
    report["eager_load"] = eager.load_report
    # ---------------- THE CHECKS (design 00 section 2.8) ----------------
    # The engine wrapper and the eager oracle are two models in ONE process, so a disagreement on
    # config, execution, toolchain or weight version can only be composition -- there is no
    # environment, no wheel and no launcher between them. Every check is hard: this call refuses,
    # it does not report.
    if wrapper is not None:
        from isoexec.checks.handshake import (
            compare,
            handshake,
        )

        report["checks"] = compare(wrapper, eager)
        _log(
            "CHECKS: config={config} execution={execution} topology={topo}".format(
                config=report["checks"]["digests"]["config"][:16],
                execution=report["checks"]["digests"]["execution"][:16],
                topo=report["checks"]["topology"],
            )
        )
        with open(os.path.join(args.out, "handshake.json"), "w") as fh:
            json.dump({"engine": handshake(wrapper), "trainer": handshake(eager)}, fh, indent=1, default=str)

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

    # ---------------- THE GATE: engine == trainer_score bitwise ----------------
    rows = []
    for name, R in runs.items():
        for s, v in R.items():
            n = v["n"]
            tr = T1[s]
            # prompt: engine logprob of token i (i = 1..n-1) == trainer lp[i-1]
            rows.append(
                cmp_vec(
                    f"[{name}] PREFILL seq{s} (n={n}) engine prompt_lp vs trainer_score", v["prompt_lp"], tr[: n - 1]
                )
            )
            # decode: engine logprob of generated token j (absolute position n+j) == trainer lp[n+j-1]
            rows.append(
                cmp_vec(
                    f"[{name}] DECODE seq{s} ({len(v['gen_lp'])} tok) engine sampled lp vs trainer_score",
                    v["gen_lp"],
                    tr[n - 1 : n - 1 + len(v["gen_lp"])],
                )
            )
    results["engine_vs_trainer_score"] = {
        "rows": rows,
        "match": print_rows("GATE: engine prefill+decode logprobs vs trainer_score (bitwise)", rows),
    }

    # ---------------- V14: SamplingParams.logprob_token_ids vs trainer_score ----------------
    rows = []
    for s in sids_can:
        v = g_run[s]
        n = v["n"]
        rows.append(cmp_ids(f"[G_logprob_token_ids] greedy ids vs A seq{s}", A[s]["gen_ids"], v["gen_ids"]))
        rows.append(
            cmp_vec(
                f"[G_logprob_token_ids] DECODE seq{s} ({len(v['scored_lp'])} scored tok) vs trainer_score",
                v["scored_lp"],
                T1[s][n - 1 : n - 1 + len(v["scored_lp"])],
            )
        )
        rows.append(
            cmp_vec(
                f"[G_logprob_token_ids] DECODE seq{s} vs the same rows read out of logprobs=1",
                v["scored_lp"],
                A[s]["gen_lp"][: len(v["scored_lp"])],
            )
        )
    results["engine_scored_tokens"] = {
        "rows": rows,
        "match": print_rows("V14: SamplingParams.logprob_token_ids scores the trainer's tokens", rows),
    }

    # ---------------- L3: each admitted-feature run vs trainer_score, bitwise ----------------
    # Every case gets its OWN trainer reference, built from that run's own generated ids, so the case
    # stands alone: it is not "this run agrees with run A, which agrees with the trainer".
    l3_chunked = report["l3_config"]["chunked_prefill"] and (
        report["l3_config"]["max_num_batched_tokens"] < report["l3_config"]["longest_prompt"]
    )
    if l3_runs or l3_chunked:
        rows = []
        if l3_chunked:
            # (b) CHUNKED PREFILL vs WHOLE. There is no separate run for this one: the whole gate is
            # the chunked arm, and every `engine_vs_trainer_score` row above was measured with the
            # longest prompt's prefill split across scheduler steps. The row here asserts that the
            # split actually happened -- a cap at or above the longest prompt would leave the gate
            # green while measuring the whole-prompt arm twice.
            cap = report["l3_config"]["max_num_batched_tokens"]
            longest = report["l3_config"]["longest_prompt"]
            rows.append(
                {
                    "name": f"[chunked_prefill] max_num_batched_tokens {cap} < longest prompt {longest}, so the "
                    f"prefill was split into {-(-longest // cap)} scheduler steps",
                    "n": 1,
                    "n_diff": 0,
                    "max_abs_diff": 0.0,
                    "status": "PASS",
                }
            )
            _log(f"chunked prefill: max_num_batched_tokens {cap} vs longest prompt {longest}")
        for name, R in l3_runs.items():
            order = list(R)
            full_x = {s: prompts[s] + R[s]["gen_ids"] for s in order}
            Tx = trainer_score(eager, full_x, order, dev)
            for s in order:
                v = R[s]
                n = v["n"]
                # trainer row i-1 is the logprob of prompt token i, so the engine's returned
                # positions index the reference directly -- no slice that assumes they are contiguous.
                # A run that asked for no prompt logprobs at all contributes no prefill row; the
                # `num_cached_tokens` assertion below is what keeps that case from being vacuous.
                if v["prompt_lp"]:
                    rows.append(
                        cmp_vec(
                            f"[{name}] PREFILL seq{s} (n={n}, {len(v['prompt_lp'])} of {n - 1} positions, "
                            f"{v['num_cached_tokens']} cached) engine prompt_lp vs trainer_score",
                            v["prompt_lp"],
                            [Tx[s][i - 1] for i in v["prompt_lp_at"]],
                        )
                    )
                rows.append(
                    cmp_vec(
                        f"[{name}] DECODE seq{s} ({len(v['gen_lp'])} tok) engine sampled lp vs trainer_score",
                        v["gen_lp"],
                        Tx[s][n - 1 : n - 1 + len(v["gen_lp"])],
                    )
                )
        # (a) the hit is also compared DIRECTLY against the miss, and the hit has to be a real hit:
        # a run that cached nothing is run A again and would pass every row above vacuously.
        if "E_prefix_cache_hit" in l3_runs:
            E = l3_runs["E_prefix_cache_hit"]
            for s in sids_can:
                rows.append(
                    cmp_ids(f"[E_prefix_cache_hit] greedy ids vs A (miss) seq{s}", A[s]["gen_ids"], E[s]["gen_ids"])
                )

                rows.append(
                    cmp_vec(f"[E_prefix_cache_hit] decode lp vs A (miss) seq{s}", A[s]["gen_lp"], E[s]["gen_lp"])
                )
            cached = {s: E[s]["num_cached_tokens"] for s in sids_can}
            report["prefix_cache_hit_tokens"] = {
                "miss": {s: A[s]["num_cached_tokens"] for s in sids_can},
                "hit": cached,
            }
            hit_is_real = all(cached[s] > 0 for s in sids_can)
            rows.append(
                {
                    "name": f"[E_prefix_cache_hit] vLLM served cached prompt tokens on every sequence {cached}",
                    "n": len(sids_can),
                    "n_diff": 0 if hit_is_real else len(sids_can),
                    "max_abs_diff": 0.0,
                    "status": "PASS" if hit_is_real else "FAIL",
                }
            )
            _log(f"prefix cache: miss run cached {report['prefix_cache_hit_tokens']['miss']}, hit run cached {cached}")
        if pad_batches:
            landed = report["decode_padding"]
            distinct = len({v for v in landed.values() if v is not None}) == len(landed)
            rows.append(
                {
                    "name": f"[F_decode_pad] the batch sizes land on DIFFERENT cudagraph capture sizes {landed}",
                    "n": len(landed),
                    "n_diff": 0 if distinct else len(landed),
                    "max_abs_diff": 0.0,
                    "status": "PASS" if distinct else "FAIL",
                }
            )
            _log(f"decode padding: capture sizes {report['cudagraph_capture_sizes']}; batches land on {landed}")
        results["l3_admitted_features"] = {
            "rows": rows,
            "match": print_rows("L3: prefix-cache hit / chunked prefill / decode padding vs trainer_score", rows),
        }

    # ---------------- the temperature != 1 case (cross-lane, SGLang track 56414b4) ----------------
    # SGLang's returned logprobs ARE temperature-scaled, so its gate references decode rows at T. vLLM's
    # are not: under `logprobs_mode="raw_logprobs"` -- the only mode `install_refusals` admits --
    # `Sampler.forward` computes `raw_logprobs = compute_logprobs(logits)` at v1/sample/sampler.py:85-89,
    # BEFORE `apply_temperature` (:96-101, :237) and before every processor, and returns those. So the
    # correct vLLM reference for BOTH the prompt and the decode rows is trainer_score at T=1, and that is
    # what is gated. The row against trainer_score(T) is recorded to SHOW the scaling is absent rather
    # than assumed, and is deliberately not part of the verdict.
    if runs_t is not None:
        full_t = {s: prompts[s] + runs_t[s]["gen_ids"] for s in sids_can}
        ref_1 = trainer_score(eager, full_t, sids_can, dev)
        ref_T = trainer_score(eager, full_t, sids_can, dev, temperature=T_case)
        rows, unscaled_rows = [], []
        for s in sids_can:
            v = runs_t[s]
            n = v["n"]
            rows.append(
                cmp_vec(
                    f"[T={T_case}] PREFILL seq{s} (n={n}) engine prompt_lp vs trainer_score(T=1)",
                    v["prompt_lp"],
                    ref_1[s][: n - 1],
                )
            )
            rows.append(
                cmp_vec(
                    f"[T={T_case}] DECODE seq{s} ({len(v['gen_lp'])} sampled tok) engine lp vs trainer_score(T=1)",
                    v["gen_lp"],
                    ref_1[s][n - 1 : n - 1 + len(v["gen_lp"])],
                )
            )
            unscaled_rows.append(
                cmp_vec(
                    f"[T={T_case}] (INFORMATIONAL, expected RED) DECODE seq{s} engine lp vs trainer_score(T={T_case})",
                    v["gen_lp"],
                    ref_T[s][n - 1 : n - 1 + len(v["gen_lp"])],
                )
            )
        results["engine_vs_trainer_score_temperature"] = {
            "rows": rows,
            "match": print_rows(f"GATE: engine logprobs at temperature {T_case} vs trainer_score(T=1)", rows),
        }
        report["temperature_scaling_absent_evidence"] = {
            "note": "vLLM returns pre-temperature raw logprobs; these rows are EXPECTED to differ and are not gated",
            "rows": unscaled_rows,
        }
        print_rows(f"evidence (not gated): the same engine rows vs trainer_score(T={T_case})", unscaled_rows)
        # And the defect the SGLang track found, measured on this GPU with this model's real logits.
        report["temperature_divide_spelling"] = temperature_divide_spelling(eager, full_t, sids_can, dev, T_case)
        _log(f"temperature-divide spelling probe: {report['temperature_divide_spelling']}")

    # ---------------- per-layer diagnosis (localize any red) ----------------
    if args.diagnose_sid and wrapper is None:
        _log("diagnosis skipped: the engine model lives in worker subprocesses (TP>1)")
    if args.diagnose_sid and wrapper is not None:
        diag = {}
        for sid in args.diagnose_sid:
            src = A if sid in A else runs.get("D_chunk_boundary", {})
            d = diagnose_layers(
                wrapper, llm, eager, prompts[sid], sp, dev, gen_ids_expected=src.get(sid, {}).get("gen_ids")
            )
            diag[str(sid)] = d
            _log(
                f"diagnose seq{sid} (n={d['n']}): first divergence {d['first_divergence']}; gen matches main run: {d['gen_matches_main_run']}"
            )
            for row in d["positions"]:
                if row["first_bad_stage"]:
                    _log(
                        f"   pos {row['position']} (forward T={row['forward_T']}): first bad stage {row['first_bad_stage']} max|d|={row['max_abs_diff']:.3e}"
                    )
        report["diagnosis"] = diag

    # ---------------- engagement / diagnostics ----------------
    # The obligation LEDGER stood here: a count of ok/refused/logged/missing obligations plus a note
    # saying that at --manifest-strict=0 the refusals were logged and the run continued, so a PASS on
    # the bitwise rows said nothing about them. There is no strict flag and nothing to demote now.
    # What the ledger's engagement half measured is check 6, and it is HARD: the wrapper's forward
    # refuses on its second real batch if any censused impl served no new calls, so a green RESULT
    # line below already carries it.
    if wrapper is not None:
        report["engagement"] = {
            "engine": (getattr(wrapper, "_isoexec_checks", None).engagement if _has_checks(wrapper) else None),
            "trainer": (getattr(eager, "_isoexec_checks", None).engagement if _has_checks(eager) else None),
        }
    try:
        from isoexec.ops.logprobs.logprobs_sm90 import integration as lp

        report["rowinv_census"] = lp.stats()
    except Exception as e:  # noqa: BLE001
        report["rowinv_census"] = {"error": repr(e)}
    try:
        from isoexec.ops.gdn.gdn_sm90.gdn_cpr_state import CPR_LAYERS

        report["cpr_layers"] = [
            {
                "capacity": ly.capacity,
                "chunk_size": ly.chunk_size,
                "native_core": ly._native_core,
                "ssm_dtype": str(ly.ssm_state.dtype),
            }
            for ly in CPR_LAYERS
        ]
    except Exception as e:  # noqa: BLE001
        report["cpr_layers"] = {"error": repr(e)}

    report["results"] = results
    report["wall_s"] = round(time.time() - t0, 1)
    report["footprint_mib"] = {
        "torch_peak_allocated": torch.cuda.max_memory_allocated() >> 20,
        "torch_peak_reserved": torch.cuda.max_memory_reserved() >> 20,
    }
    _reads_ok = (report.get("checkpoint_reads") or {}).get("VERDICT", "PASS") == "PASS"
    _pool = report.get("gdn_pool") or {}
    _pool_ok = _pool.get("spec_idempotent", True) and _pool.get("buffers_registered", True)
    _temp = results.get("engine_vs_trainer_score_temperature")
    _l3 = results.get("l3_admitted_features")
    _v14 = results.get("engine_scored_tokens")
    gate_ok = (
        results["engine_vs_trainer_score"]["match"]
        and results["engine_composition_invariance"]["match"]
        and results["trainer_composition_invariance"]["match"]
        and _reads_ok
        and _pool_ok
        and (_temp is None or _temp["match"])
        and (_l3 is None or _l3["match"])
        and (_v14 is None or _v14["match"])
    )
    report["GATE"] = "PASS" if gate_ok else "FAIL"
    with open(os.path.join(args.out, "gate.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    with open(os.path.join(args.out, "gate.md"), "w") as fh:
        fh.write(f"# vLLM gate: {report['GATE']}\n\n| check | rows | status |\n|---|---|---|\n")
        for k, v in results.items():
            fh.write(f"| {k} | {len(v['rows'])} | {'PASS' if v['match'] else 'FAIL'} |\n")
        fh.write("\n## reds\n")
        for k, v in results.items():
            for r in v["rows"]:
                if r["status"] != "PASS":
                    fh.write(f"- {k}: {json.dumps(r, default=str)}\n")
    if report.get("checks"):
        # On the RESULT line, not only in the artifact: the composition the two sides agreed on.
        _log(
            "CHECKS: config={} execution={} scoring={}".format(
                report["checks"]["digests"]["config"][:16],
                report["checks"]["digests"]["execution"][:16],
                report["checks"]["scoring"],
            )
        )
    _log(
        f"RESULT: {report['GATE']} (engine==trainer {results['engine_vs_trainer_score']['match']}, engine-invariance "
        f"{results['engine_composition_invariance']['match']}, trainer-invariance {results['trainer_composition_invariance']['match']}); "
        f"wall {report['wall_s']}s; peak {report['footprint_mib']}; "
        f"ckpt-reads-after-shard {(report.get('checkpoint_reads') or {}).get('after_shard', 'n/a')}; "
        f"gdn-pool {_pool.get('total_pool_mib', 'n/a')} MiB (spec idempotent {_pool.get('spec_idempotent', 'n/a')}, "
        f"buffers {_pool.get('buffers_registered', 'n/a')})"
        + (f"; logprob_token_ids {_v14['match']}" if _v14 is not None else "")
        + (f"; temperature-{T_case} {_temp['match']}" if _temp is not None else "")
        + (
            f"; L3 {_l3['match']} (prefix-caching {bool(args.prefix_caching)}, "
            f"max_num_batched_tokens {report['l3_config']['max_num_batched_tokens']} vs longest prompt "
            f"{report['l3_config']['longest_prompt']}, decode paddings {report['decode_padding']})"
            if _l3 is not None
            else ""
        )
    )
    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
