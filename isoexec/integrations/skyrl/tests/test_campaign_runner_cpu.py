"""CPU tests of the campaign runner's log-derived judgements (tools/validation/run_skyrl_case.py)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

RUNNER = pathlib.Path(__file__).resolve().parents[4] / "tools" / "validation" / "run_skyrl_case.py"


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("isoexec_campaign_runner", RUNNER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _pairs(runner, text: str):
    weights = [
        {"end": end, "version": version, "sha256": sha, "who": who or None, "source": source or None}
        for end, version, sha, who, source in runner.WEIGHTS_RE.findall(text)
    ]
    return runner.weight_sync_pairs(weights)


def test_online_prescore_receipts_parse_strict_json_and_preserve_malformed_records(runner):
    import json

    receipt = {"status": "PASS", "global_step": 1, "rows": 8, "vocab_size": 16,
               "compared_elements": 128, "participant_completions": 4,
               "forward_calls": 1, "shape_dp_pp_cp_tp": [1, 1, 1, 4]}
    parsed = runner.parse_log(
        "[ISOEXEC-PRESCORE] PASS " + json.dumps(receipt) + "\n"
        "[ISOEXEC-PRESCORE] PASS {not json}\n"
    )
    assert parsed["online_prescore"] == [receipt, {"malformed": True}]


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "wrong_step",
        "wrong_shape",
        "wrong_vocab",
        "short_elements",
        "missing_participant",
        "zero_rows",
        "stale_version",
        "malformed_version",
        "changed_run",
        "duplicate_plan",
        "no_forward_call",
    ],
)
def test_online_prescore_receipt_cannot_pass_on_counts_or_pass_string_alone(runner, damage):
    base = {"status": "PASS", "plan_id": "plan-1", "global_step": 1, "weight_version": 1,
            "trainer_weight_version": "run:00000000000000000001", "rows": 8, "vocab_size": 16,
            "compared_elements": 128, "participant_completions": 2,
            "forward_calls": 1, "shape_dp_pp_cp_tp": [1, 1, 1, 2]}
    receipts = [dict(base), {**base, "global_step": 2, "weight_version": 2,
                            "trainer_weight_version": "run:00000000000000000002", "plan_id": "plan-2"}]
    if damage == "missing":
        receipts.pop()
    elif damage == "wrong_step":
        receipts[1]["global_step"] = 3
    elif damage == "wrong_shape":
        receipts[0]["shape_dp_pp_cp_tp"] = [1, 1, 1, 1]
    elif damage == "wrong_vocab":
        receipts[0]["vocab_size"] = 8
    elif damage == "short_elements":
        receipts[0]["compared_elements"] -= 1
    elif damage == "missing_participant":
        receipts[0]["participant_completions"] = 1
    elif damage == "zero_rows":
        receipts[0]["rows"] = 0
    elif damage == "stale_version":
        receipts[0]["trainer_weight_version"] = "run:00000000000000000000"
    elif damage == "malformed_version":
        receipts[0]["trainer_weight_version"] = "bad"
    elif damage == "changed_run":
        receipts[1]["trainer_weight_version"] = "other:00000000000000000002"
    elif damage == "duplicate_plan":
        receipts[1]["plan_id"] = "plan-1"
    else:
        receipts[0]["forward_calls"] = 0
    assert not all(runner.online_prescore_predicates(receipts, 2, 16, [1, 1, 1, 2]).values())


def test_online_prescore_receipts_pass_only_with_both_exact_versions(runner):
    receipts = [
        {"status": "PASS", "plan_id": f"plan-{step}", "global_step": step, "weight_version": step,
         "trainer_weight_version": f"run:{step:020d}", "rows": 8, "vocab_size": 16,
         "compared_elements": 128, "participant_completions": 2,
         "forward_calls": 1, "shape_dp_pp_cp_tp": [1, 1, 1, 2]}
        for step in (1, 2)
    ]
    assert all(runner.online_prescore_predicates(receipts, 2, 16, [1, 1, 1, 2]).values())


def test_terminal_compare_marker_starts_a_distinct_generation_step(runner):
    parsed = runner.parse_log(
        "Started: 'generate'\n"
        '(VLLMServerActor pid=7) "POST /skyrl/v1/generate HTTP/1.1" 200\n'
        "[ISOEXEC-VALIDATION] START terminal_compare global_step=2\n"
        '(VLLMServerActor pid=7) "POST /skyrl/v1/generate HTTP/1.1" 200\n'
    )
    assert parsed["generate_by_server"] == {"7": {1: 1, 2: 1}}


def _engine_sp_notes():
    return [
        {"pid": 80 + rank, "weight_version": version, "phase": phase, "tp": 2, "tp_rank": rank,
         "actual_tokens": actual, "padded_tokens": total, "stream_tokens": total // 2,
         "chunk": [rank * total // 2, (rank + 1) * total // 2], "reconstructed_tokens": total,
         "norms": [{"layer": layer, "site": site, "tokens": total // 2}
                   for layer in range(2) for site in ("attn.pre_norm", "mlp.pre_norm")]}
        for version in ("v1", "v2", "v3") for phase, actual, total in (("prefill", 3, 4), ("decode", 1, 2))
        for rank in range(2)
    ]


def test_engine_sp_requires_real_norm_work_on_every_version_and_phase(runner):
    import json

    notes = _engine_sp_notes()
    parsed = runner.parse_log("\n".join("(VLLMServerActor pid=1) [ISOEXEC-ENGINE-SP] " + json.dumps(n) for n in notes))
    assert parsed["engine_sp_notes"] == notes
    checks = runner.engine_sequence_parallel_coverage(notes, {v: ["80", "81"] for v in ("v1", "v2", "v3")}, 2, 2)
    assert all(checks.values()), checks


def test_engine_sp_launch_overrides_select_real_layout_and_force_singleton_decode(runner):
    import json
    from types import SimpleNamespace

    args = SimpleNamespace(max_model_len=256, samples_per_prompt=2, seed=42, max_prompt_length=128,
                           gpu_memory_utilization=0.3, max_num_batched_tokens=512, max_generate_length=8)
    topo = {"trainer": {"TP": 2, "PP": 1, "CP": 1, "dense_DP": 1, "EP": 1, "SP": False},
            "inference": {"TP": 2, "PP": 1, "DP": 1, "EP": 1, "SP": True, "num_engines": 1}}
    values = runner.overrides_for(args, pathlib.Path("/model"), pathlib.Path("/data"), pathlib.Path("/out"),
                                  2, 4, topo=topo, data_cfg={"engine_max_num_seqs": 1})
    engine = json.loads(values["generator.inference_engine.engine_init_kwargs"])
    assert engine["max_num_seqs"] == 1
    assert engine["compilation_config"]["pass_config"] == {"enable_sp": True, "sp_min_token_num": 1}
    assert values["generator.inference_engine.enable_prefix_caching"] == "false"


@pytest.mark.parametrize("damage", ["missing_rank", "missing_version", "full_norm", "wrong_pid", "wrong_chunk",
                                     "missing_layer", "duplicate", "no_padding", "malformed"])
def test_engine_sp_configuration_banner_or_partial_evidence_cannot_pass(runner, damage):
    notes = _engine_sp_notes()
    if damage == "missing_rank":
        notes = [n for n in notes if n["tp_rank"] == 0]
    elif damage == "missing_version":
        notes = [n for n in notes if n["weight_version"] != "v3"]
    elif damage == "full_norm":
        notes[0]["norms"][0]["tokens"] *= 2
    elif damage == "wrong_pid":
        notes[0]["pid"] = 999
    elif damage == "wrong_chunk":
        notes[1]["chunk"] = notes[0]["chunk"]
    elif damage == "missing_layer":
        notes[0]["norms"] = notes[0]["norms"][:2]
    elif damage == "duplicate":
        notes.append(notes[0])
    elif damage == "no_padding":
        for note in notes:
            note["actual_tokens"] = note["padded_tokens"]
    else:
        notes.append({"malformed": True})
    checks = runner.engine_sequence_parallel_coverage(notes, {v: ["80", "81"] for v in ("v1", "v2", "v3")}, 2, 2)
    assert not all(checks.values()), damage


SENT = "[ISOEXEC-WEIGHTS] sent version=run:01 sha256={sha} rank={rank}\n"
ACK_OLD = "[ISOEXEC-WEIGHTS] applied version=run:01 sha256={sha} pid={pid}\n"
ACK = "[ISOEXEC-WEIGHTS] applied version=run:01 sha256={sha} pid={pid} source_sha256={src} layout={layout} updated=7\n"


def test_unsharded_destination_agrees_on_the_applied_digest(runner):
    (pair,) = _pairs(runner, SENT.format(sha="aa", rank=0) + ACK_OLD.format(sha="aa", pid=7))
    assert pair["agree"] and pair["sent"] == ["aa"] and pair["acks"][0]["source"] == "aa"


def test_local_layout_has_one_sent_digest_per_engine_tp_rank(runner):
    # Four trainer ranks feed two engine TP ranks over CUDA IPC: two distinct streams, and the
    # acknowledgements arrive in any order. The old last-line-wins pairing failed this half the time.
    text = "".join(SENT.format(sha=f"d{r % 2}", rank=r) for r in range(4))
    text += ACK_OLD.format(sha="d1", pid=9) + ACK_OLD.format(sha="d0", pid=8)
    (pair,) = _pairs(runner, text)
    assert pair["agree"] and pair["sent"] == ["d0", "d1"] and len(pair["acks"]) == 2


def test_full_layout_shards_are_judged_by_their_source_digest(runner):
    text = SENT.format(sha="ff", rank=0)
    text += ACK.format(sha="a0", pid=8, src="ff", layout="full") + ACK.format(sha="a1", pid=9, src="ff", layout="full")
    (pair,) = _pairs(runner, text)
    assert pair["agree"] and [a["applied"] for a in pair["acks"]] == ["a0", "a1"]


@pytest.mark.parametrize(
    "text",
    [
        SENT.format(sha="ff", rank=0) + ACK.format(sha="a0", pid=8, src="ee", layout="full"),  # a different stream
        SENT.format(sha="ff", rank=0) + ACK_OLD.format(sha="a0", pid=8),  # sharded ack without a source digest
        SENT.format(sha="ff", rank=0),  # nobody acknowledged
        ACK.format(sha="a0", pid=8, src="ff", layout="full"),  # nobody sent
    ],
)
def test_disagreement_is_not_agreement(runner, text):
    (pair,) = _pairs(runner, text)
    assert pair["agree"] is False


def test_engine_pipeline_stage_lines_are_attributed_to_their_replica_and_worker(runner):
    prefix = "(VLLMServerActor pid=100) (EngineCore pid=200) (RayWorkerProc pid={pid}) (Worker_PP{pp}_TP{tp} pid={pid}) "
    lines = []
    for pid, pp, tp, rows, pre, post in ((301, 0, 0, (0, 2), True, False), (302, 0, 1, (0, 2), True, False),
                                         (303, 1, 0, (2, 4), False, True), (304, 1, 1, (2, 4), False, True)):
        lines.append(
            prefix.format(pid=pid, pp=pp, tp=tp)
            + f"[ISOEXEC-ENGINE-PP] STAGE pid={pid} pp_rank={pp} pp=2 tp_rank={tp} tp=2 rows=[{rows[0]},{rows[1]}) "
            f"of=4 pre={pre} post={post} parameters=17"
        )
        source = "embed" if pre else "previous_stage"
        lines.append(
            prefix.format(pid=pid, pp=pp, tp=tp)
            + f"[ISOEXEC-ENGINE-PP] FORWARD#1 pid={pid} pp_rank={pp} rows=[{rows[0]},{rows[1]}) tokens=12 input={source} "
            "in_dtype=torch.bfloat16 in_shape=(12, 32) output=intermediate"
        )
    parsed = runner.parse_log("\n".join(lines))
    stages = parsed["engine_stages"]
    assert set(stages) == {"100"} and set(stages["100"]) == {"301", "302", "303", "304"}
    assert stages["100"]["303"] == {"pp_rank": 1, "pp": 2, "tp_rank": 0, "tp": 2, "rows": [2, 4], "of": 4, "pre": False, "post": True}
    forwards = parsed["engine_stage_forwards"]
    assert forwards["301"]["input"] == "embed" and forwards["304"]["input"] == "previous_stage"


def test_context_parallel_negative_control_owner_follows_the_predictor_token(runner, tmp_path):
    """real_length 30 at tp=1, cp=2 pads to 32: chunks of 8 -> rank 0 holds [0,8) and [24,32), rank 1
    holds [8,24). The injected row's owner is whoever holds the token BEFORE the target."""
    import json

    data = tmp_path / "data.jsonl"
    rows = [{"response_token_index": i, "prefix_length": 20 + i} for i in range(8)]
    data.write_text(json.dumps({"global_step": 1, "sample_index": 0, "real_length": 30, "expected_rows": rows}) + "\n")
    trainer = {"TP": 1, "CP": 2, "dense_DP": 1, "PP": 1}

    def owner(col, vocab_index=5, trainer=trainer):
        injection = {"global_step": 1, "sample_index": 0, "response_token_index": col, "vocab_index": vocab_index}
        return runner.context_parallel_owner(data, injection, trainer, 128)

    assert owner(0) == 1  # predictor at position 19: chunk 2 -> rank 1
    assert owner(4) == 1  # predictor 23: still chunk 2
    assert owner(5) == 0  # predictor 24: chunk 3 -> rank 0
    # with TP=2 the sequence pads to a multiple of 8 (same 32 here) and ranks are tp-fastest, then cp
    tp2 = {"TP": 2, "CP": 2, "dense_DP": 1, "PP": 1}
    assert owner(0, vocab_index=100, trainer=tp2) == 1 + 2 * 1
    assert owner(5, vocab_index=3, trainer=tp2) == 0 + 2 * 0
    with pytest.raises(ValueError, match="dense_DP=1 only"):
        owner(0, trainer={"TP": 1, "CP": 2, "dense_DP": 2, "PP": 1})
    # only the last pipeline stage scores: PP=2 moves every owner behind the first stage's tp*cp ranks
    assert owner(0, trainer={"TP": 1, "CP": 2, "dense_DP": 1, "PP": 2}) == 2 + 1
    assert owner(5, vocab_index=100, trainer={"TP": 2, "CP": 2, "dense_DP": 1, "PP": 2}) == 4 + 1 + 2 * 0


def test_context_parallel_ranks_expected_clean_are_the_ones_that_own_rows(runner, tmp_path):
    """A CP rank that holds none of the sample's selected rows compares nothing and records nothing."""
    import json

    data = tmp_path / "data.jsonl"

    def ownership(prefixes, trainer, col=0, vocab_index=5):
        rows = [{"response_token_index": i, "prefix_length": p} for i, p in enumerate(prefixes)]
        record = {"global_step": 1, "sample_index": 0, "real_length": 30, "expected_rows": rows}
        data.write_text(json.dumps(record) + "\n")
        injection = {"global_step": 1, "sample_index": 0, "response_token_index": col, "vocab_index": vocab_index}
        return runner.context_parallel_ownership(data, injection, trainer, 128)

    cp2 = {"TP": 1, "CP": 2, "dense_DP": 1, "PP": 1}
    # predictors 19..22 all sit in chunk 2 (rank 1): rank 0 owns nothing and is NOT expected clean
    assert ownership([20, 21, 22, 23], cp2) == {"owner": 1, "ranks_with_rows": [1]}
    # predictors 22..25 straddle the chunk 2 / chunk 3 boundary at 24: both ranks own rows
    assert ownership([23, 24, 25, 26], cp2) == {"owner": 1, "ranks_with_rows": [0, 1]}
    # TP=2: both TP ranks of an owning CP rank compare (their vocabulary slices); the flip picks one
    tp2 = {"TP": 2, "CP": 2, "dense_DP": 1, "PP": 1}
    assert ownership([20, 21], tp2, vocab_index=100) == {"owner": 3, "ranks_with_rows": [2, 3]}
    # an injection the driver never recorded is unknown, never a guessed rank 0
    assert runner.context_parallel_ownership(data, {"global_step": 9, "sample_index": 0, "response_token_index": 0, "vocab_index": 1}, cp2, 128) == {"owner": -1, "ranks_with_rows": []}


def test_context_parallel_log_lines_are_parsed_per_rank(runner):
    text = "\n".join(
        f"(MegatronPolicyWorkerBase pid={100 + r}) [ISOEXEC-CP] pid={100 + r} cp_rank={r} cp=2 sequences=2 "
        f"global_tokens=64 local_tokens=32 chunk_sizes=[8, 8] first_positions=[0, 1] pre_process=True "
        f"post_process=True layout=gather_full_keep_owned forward=1"
        for r in (0, 1)
    )
    notes = runner.parse_log(text)["cp_notes"]
    assert [(n["cp_rank"], n["cp"], n["global_tokens"], n["local_tokens"]) for n in notes] == [(0, 2, 64, 32), (1, 2, 64, 32)]


def _stage(pp_rank, offset, count, pre, post):
    return {"pp_rank": pp_rank, "offset": offset, "count": count, "pre_process": pre, "post_process": post}


def test_pipeline_stages_are_judged_per_stage_not_per_worker(runner):
    """C1-a04: TP2 x PP2 prints one line per WORKER, so each stage appears twice with the same rows."""
    workers = {
        "96484": _stage(0, 0, 2, True, False),
        "95892": _stage(0, 0, 2, True, False),
        "96485": _stage(1, 2, 2, False, True),
        "96482": _stage(1, 2, 2, False, True),
    }
    judged = runner.trainer_stage_predicates(workers, 2, 2, 4)
    assert all(judged["predicates"].values()), judged
    assert judged["workers_per_stage"] == {"0": 2, "1": 2} and judged["rows_covered"] == 4


def test_pipeline_stage_predicates_refuse_a_wrong_staffing_a_gap_and_a_disagreement(runner):
    one_per_stage = {"1": _stage(0, 0, 2, True, False), "2": _stage(1, 2, 2, False, True)}
    assert all(runner.trainer_stage_predicates(one_per_stage, 2, 1, 4)["predicates"].values())
    # contiguous stages that stop short of the checkpoint's layer count are a truncated decoder
    assert not runner.trainer_stage_predicates(one_per_stage, 2, 1, 6)["predicates"]["pp_stages_tile_decoder"]
    # a stage short of a worker
    assert not runner.trainer_stage_predicates(one_per_stage, 2, 2, 4)["predicates"]["pp_stage_count_matches"]
    # a missing pipeline rank
    assert not runner.trainer_stage_predicates({"1": _stage(0, 0, 4, True, True)}, 2, 1, 4)["predicates"][
        "pp_stage_count_matches"
    ]
    # a gap between the stages
    gap = {"1": _stage(0, 0, 2, True, False), "2": _stage(1, 3, 1, False, True)}
    assert not runner.trainer_stage_predicates(gap, 2, 1, 4)["predicates"]["pp_stages_tile_decoder"]
    # two workers of one stage that disagree about its rows
    split = {
        "1": _stage(0, 0, 2, True, False),
        "2": _stage(0, 0, 1, True, False),
        "3": _stage(1, 2, 2, False, True),
        "4": _stage(1, 2, 2, False, True),
    }
    judged = runner.trainer_stage_predicates(split, 2, 2, 4)["predicates"]
    assert not judged["pp_stage_workers_agree"] and not judged["pp_stages_tile_decoder"]
    # both ends on one stage
    ends = {"1": _stage(0, 0, 2, True, True), "2": _stage(1, 2, 2, False, True)}
    assert not runner.trainer_stage_predicates(ends, 2, 1, 4)["predicates"]["pp_one_first_one_last_stage"]
    assert not any(runner.trainer_stage_predicates({}, 2, 1, 4)["predicates"].values())


def _census(ep_rank, sent, received, steps=(1, 2)):
    """Cumulative census of one worker: the same per-step vectors at every step."""
    return {
        st: {"ep_rank": ep_rank, "routes_sent": [v * st for v in sent], "routes_received": [v * st for v in received]}
        for st in steps
    }


def test_expert_routes_are_judged_per_owner(runner):
    census = {"10": _census(0, [3, 5], [3, 4]), "11": _census(1, [4, 2], [5, 2])}
    judged = runner.expert_route_predicates(census, 2, 2)
    assert all(judged["predicates"].values()), judged
    assert judged["received_by_owner_per_step"] == {"1": {"g0": [7, 7]}, "2": {"g0": [7, 7]}}
    assert judged["received_from_others_per_step"] == {"1": {"g0": [4, 5]}, "2": {"g0": [4, 5]}}


def test_a_starved_expert_owner_fails_even_when_every_requester_was_served(runner):
    """Owner 1 receives nothing; owner 0 receives from both requesters. Summing the receive vectors
    elementwise over workers (indexed by REQUESTER) is positive everywhere and used to pass."""
    census = {"10": _census(0, [3, 0], [3, 5]), "11": _census(1, [5, 0], [0, 0])}
    judged = runner.expert_route_predicates(census, 2, 2)["predicates"]
    assert judged["expert_owner_count_matches_ep"]
    assert not judged["every_expert_owner_receives_routes_each_step"]


def test_expert_routes_need_every_owner_every_step_and_a_rank_crossing(runner):
    # an owner that never printed a census
    assert not runner.expert_route_predicates({"10": _census(0, [3, 5], [3, 4])}, 2, 2)["predicates"][
        "expert_owner_count_matches_ep"
    ]
    # too few steps
    one_step = {"10": _census(0, [3, 5], [3, 4], steps=(1,)), "11": _census(1, [4, 2], [5, 2], steps=(1,))}
    assert not runner.expert_route_predicates(one_step, 2, 2)["predicates"][
        "every_expert_owner_receives_routes_each_step"
    ]
    # every route stays on its own rank: owners are fed, nothing crosses
    local_only = {"10": _census(0, [3, 0], [3, 0]), "11": _census(1, [0, 2], [0, 2])}
    judged = runner.expert_route_predicates(local_only, 2, 2)["predicates"]
    assert judged["every_expert_owner_receives_routes_each_step"] and not judged["expert_routes_cross_ranks_each_step"]


def test_a_sent_digest_nobody_acknowledged_is_not_agreement(runner):
    """Local layout, engine TP2: both workers acknowledge rank 0's stream; rank 1's was never delivered."""
    weights = [
        {"end": "sent", "version": "run:1", "sha256": "aa", "who": "0"},
        {"end": "sent", "version": "run:1", "sha256": "bb", "who": "1"},
        {"end": "applied", "version": "run:1", "sha256": "a0", "who": "10", "source": "aa"},
        {"end": "applied", "version": "run:1", "sha256": "a1", "who": "11", "source": "aa"},
    ]
    pair = runner.weight_sync_pairs(weights)[0]
    assert not pair["agree"] and pair["unacknowledged"] == ["bb"]
    weights[-1]["source"] = "bb"
    pair = runner.weight_sync_pairs(weights)[0]
    assert pair["agree"] and pair["unacknowledged"] == []


_SENT = "(MegatronPolicyWorkerBase pid={pid}) [ISOEXEC-WEIGHTS] sent version=run:1 sha256={sha} rank={rank} layout=local dst_tp={dst}/2"
_APPLIED = (
    "(VLLMServerActor pid={actor}) (EngineCore pid=7) (RayWorkerProc pid={pid}) (Worker_PP{pp}_TP{tp} pid={pid}) "
    "[ISOEXEC-WEIGHTS] applied version=run:1 sha256={applied} pid={pid} source_sha256={src} layout=local updated=25 "
    "tp={tp}/2 pp={pp}/2"
)


def _identity_log(acks):
    lines = [_SENT.format(pid=100 + r, sha="aa" if r % 2 == 0 else "bb", rank=r, dst=r % 2) for r in range(4)]
    lines += [_APPLIED.format(actor=9, pid=200 + i, applied=f"c{i}", src=src, tp=tp, pp=pp) for i, (pp, tp, src) in enumerate(acks)]
    return "\n".join(lines)


def test_a_stream_is_judged_against_the_worker_it_was_cut_for(runner):
    good = [(0, 0, "aa"), (0, 1, "bb"), (1, 0, "aa"), (1, 1, "bb")]
    pairs = runner.weight_sync_pairs(runner.parse_log(_identity_log(good))["weights"])
    assert pairs[0]["agree"] and pairs[0]["sent_for"] == {"0/2": ["aa"], "1/2": ["bb"]} and not pairs[0]["misdelivered"]
    assert runner.weight_ack_coverage(pairs, 1, 2, 2) is True
    # swapped destinations: every digest is acknowledged, by the wrong TP rank
    swapped = [(0, 0, "bb"), (0, 1, "aa"), (1, 0, "aa"), (1, 1, "bb")]
    pairs = runner.weight_sync_pairs(runner.parse_log(_identity_log(swapped))["weights"])
    assert not pairs[0]["agree"] and pairs[0]["misdelivered"] == ["200", "201"]


def test_ack_coverage_needs_every_engine_worker_exactly_once(runner):
    missing = [(0, 0, "aa"), (0, 1, "bb"), (1, 0, "aa")]
    pairs = runner.weight_sync_pairs(runner.parse_log(_identity_log(missing))["weights"])
    assert runner.weight_ack_coverage(pairs, 1, 2, 2) is False
    twice = [(0, 0, "aa"), (0, 1, "bb"), (1, 0, "aa"), (1, 0, "aa")]
    pairs = runner.weight_sync_pairs(runner.parse_log(_identity_log(twice))["weights"])
    assert runner.weight_ack_coverage(pairs, 1, 2, 2) is False
    # a log without the identity fields is judged by the older predicates only
    old = [{"end": "sent", "version": "run:1", "sha256": "aa", "who": "0"},
           {"end": "applied", "version": "run:1", "sha256": "aa", "who": "10", "source": "aa"}]
    assert runner.weight_ack_coverage(runner.weight_sync_pairs(old), 1, 1, 1) is None


def test_a_context_parallel_case_the_harness_cannot_judge_is_refused_before_the_gpus(runner):
    cp2 = {"TP": 1, "CP": 2, "dense_DP": 1, "PP": 2}
    assert runner.context_parallel_case_refusal(cp2, {"micro_batch_per_gpu": 1}, True) is None
    assert runner.context_parallel_case_refusal(cp2, {}, True) is None
    assert "micro_batch_per_gpu" in runner.context_parallel_case_refusal(cp2, {"micro_batch_per_gpu": 2}, True)
    assert "dense_DP" in runner.context_parallel_case_refusal({**cp2, "dense_DP": 2}, {}, True)
    # nothing to attribute without a negative control, and nothing CP-specific without CP
    assert runner.context_parallel_case_refusal({**cp2, "dense_DP": 2}, {"micro_batch_per_gpu": 2}, False) is None
    assert runner.context_parallel_case_refusal({"TP": 2, "CP": 1, "dense_DP": 2}, {"micro_batch_per_gpu": 2}, True) is None


def test_expert_groups_are_counted_per_pipeline_stage(runner):
    """TP2 x PP2 with EP2 (C10): each stage owns its experts, so there is one EP group per stage
    (g0 = ranks 0-1, g2 = ranks 2-3) although there is ONE replica per expert shard."""

    def grouped(group, ep_rank, sent, received):
        census = _census(ep_rank, sent, received)
        for c in census.values():
            c["group"] = group
        return census

    staged = {"10": grouped("g0", 0, [3, 5], [3, 4]), "11": grouped("g0", 1, [4, 2], [5, 2]),
              "12": grouped("g2", 0, [1, 6], [1, 2]), "13": grouped("g2", 1, [2, 3], [6, 3])}
    judged = runner.expert_route_predicates(staged, 2, 2, expert_dp=1, pipeline_stages=2)
    assert all(judged["predicates"].values()) and judged["groups"] == ["g0", "g2"]
    # a stage whose EP group never spoke is a failure, not a smaller topology
    first_stage_only = {k: v for k, v in staged.items() if k in ("10", "11")}
    assert not runner.expert_route_predicates(first_stage_only, 2, 2, expert_dp=1, pipeline_stages=2)["predicates"][
        "expert_owner_count_matches_ep"
    ]
    # and the stage count is not a licence for extra groups on one stage
    assert not runner.expert_route_predicates(staged, 2, 2, expert_dp=1, pipeline_stages=1)["predicates"][
        "expert_owner_count_matches_ep"
    ]


def test_expert_data_parallel_groups_are_judged_separately(runner):
    """TP2 x DP2 with EP2: two EP groups (g0, g2), each with owners 0 and 1. An owner starved in g2
    must fail even though owner 1 of g0 is fed; and both groups must have spoken."""

    def grouped(group, ep_rank, sent, received):
        census = _census(ep_rank, sent, received)
        for c in census.values():
            c["group"] = group
        return census

    fed = {"10": grouped("g0", 0, [3, 5], [3, 4]), "11": grouped("g0", 1, [4, 2], [5, 2]),
           "12": grouped("g2", 0, [1, 6], [1, 2]), "13": grouped("g2", 1, [2, 3], [6, 3])}
    judged = runner.expert_route_predicates(fed, 2, 2, expert_dp=2)
    assert all(judged["predicates"].values()) and judged["groups"] == ["g0", "g2"]
    assert judged["received_by_owner_per_step"]["1"] == {"g0": [7, 7], "g2": [3, 9]}
    # the same census judged as ONE replica per shard has one group too many
    assert not runner.expert_route_predicates(fed, 2, 2, expert_dp=1)["predicates"]["expert_owner_count_matches_ep"]
    starved = dict(fed)
    starved["12"] = grouped("g2", 0, [1, 6], [1, 2])
    starved["13"] = grouped("g2", 1, [2, 0], [0, 0])
    judged = runner.expert_route_predicates(starved, 2, 2, expert_dp=2)["predicates"]
    assert judged["expert_owner_count_matches_ep"] and not judged["every_expert_owner_receives_routes_each_step"]
    # one group silent: only g0 reported
    silent = {k: v for k, v in fed.items() if k in ("10", "11")}
    assert not runner.expert_route_predicates(silent, 2, 2, expert_dp=2)["predicates"]["expert_owner_count_matches_ep"]


def test_census_lines_carry_their_group(runner):
    line = "(MegatronPolicyWorkerBase pid=7) [ISOEXEC-MOE-EP] CENSUS pid=7 ep_rank=1 ep=2 calls=3 routes_sent=[4, 2] routes_received=[5, 2] group=g2"
    old = "(MegatronPolicyWorkerBase pid=8) [ISOEXEC-MOE-EP] CENSUS pid=8 ep_rank=0 ep=2 calls=3 routes_sent=[4, 2] routes_received=[5, 2]"
    census = runner.parse_log("Started: 'generate'\n" + line + "\n" + old)["ep_census_by_worker"]
    assert [c["group"] for c in census["7"].values()] == ["g2"] and [c["group"] for c in census["8"].values()] == ["g0"]


_EP_OWNER = (
    "(VLLMServerActor pid={actor}) (EngineCore_DP{dp} pid=5) (Worker pid={pid}) [ISOEXEC-ENGINE-EP] OWNER pid={pid} "
    "ep_rank={r} ep=2 dp_rank={dp} dp=2 tp_rank=0 tp=1 experts=[{a},{b}) of=16 group_ranks=[0, 1]"
)
_EP_CENSUS = (
    "(VLLMServerActor pid={actor}) (EngineCore_DP{r} pid=5) (Worker pid={pid}) [ISOEXEC-MOE-EP] CENSUS pid={pid} "
    "ep_rank={r} ep=2 calls=9 routes_sent={sent} routes_received={recv} group=g0"
)


def test_engine_expert_parallel_owners_and_routes_are_judged_over_the_run(runner):
    log = "\n".join([
        _EP_OWNER.format(actor=1, pid=11, r=0, dp=0, a=0, b=8), _EP_OWNER.format(actor=2, pid=12, r=1, dp=1, a=8, b=16),
        "Started: 'generate'",
        _EP_CENSUS.format(actor=1, pid=11, r=0, sent="[5, 7]", recv="[5, 3]"),
        _EP_CENSUS.format(actor=2, pid=12, r=1, sent="[3, 4]", recv="[7, 4]"),
        # the trainer's own census is NOT the engine's
        "(MegatronPolicyWorkerBase pid=9) [ISOEXEC-MOE-EP] CENSUS pid=9 ep_rank=0 ep=2 calls=1 routes_sent=[1, 1] routes_received=[1, 1] group=g0",
    ])
    parsed = runner.parse_log(log)
    assert sorted(parsed["engine_ep_census_by_worker"]) == ["11", "12"] and sorted(parsed["ep_census_by_worker"]) == ["9"]
    judged = runner.engine_expert_parallel_predicates(parsed["engine_ep_owners"], parsed["engine_ep_census_by_worker"], 2)
    assert all(judged["predicates"].values()), judged
    assert judged["received_by_owner"] == {"0": 8, "1": 11} and judged["received_from_other_ranks"] == {"0": 3, "1": 7}


def test_engine_expert_parallel_predicates_refuse_a_gap_a_missing_owner_and_local_only_routes(runner):
    owners = {"11": {"replica": "1", "ep_rank": 0, "ep": 2, "dp_rank": 0, "tp_rank": 0, "experts": [0, 8], "of": 16},
              "12": {"replica": "2", "ep_rank": 1, "ep": 2, "dp_rank": 1, "tp_rank": 0, "experts": [8, 16], "of": 16}}
    census = {"11": {1: {"ep_rank": 0, "routes_sent": [5, 7], "routes_received": [5, 3]}},
              "12": {1: {"ep_rank": 1, "routes_sent": [3, 4], "routes_received": [7, 4]}}}
    judge = runner.engine_expert_parallel_predicates
    assert all(judge(owners, census, 2)["predicates"].values())
    gap = {**owners, "12": {**owners["12"], "experts": [9, 16]}}
    assert not judge(gap, census, 2)["predicates"]["engine_ep_owners_tile_the_experts"]
    assert not judge({"11": owners["11"]}, census, 2)["predicates"]["engine_ep_owner_count_matches"]
    local = {"11": {1: {"ep_rank": 0, "routes_sent": [5, 0], "routes_received": [5, 0]}},
             "12": {1: {"ep_rank": 1, "routes_sent": [0, 4], "routes_received": [0, 4]}}}
    judged = judge(owners, local, 2)["predicates"]
    assert judged["engine_ep_every_owner_received_routes"] and not judged["engine_ep_routes_crossed_ranks"]
    starved = {"11": census["11"], "12": {1: {"ep_rank": 1, "routes_sent": [3, 0], "routes_received": [0, 0]}}}
    assert not judge(owners, starved, 2)["predicates"]["engine_ep_every_owner_received_routes"]
    assert not any(judge({}, {}, 2)["predicates"].values())


def test_evidence_is_judged_only_after_it_stops_changing(runner, tmp_path):
    """C6-a01: the driver exited on the owner's refusal while two other ranks were still writing."""
    rows = tmp_path / "rows"
    (rows / "rank0000").mkdir(parents=True)
    events = rows / "rank0000" / "events.jsonl"
    events.write_text("{}\n")
    now = [0.0]
    writes = iter([lambda: events.write_text("{}\n{}\n"), lambda: (rows / "rank0001").mkdir(), None, None])

    def sleep(seconds):
        now[0] += seconds
        step = next(writes, None)
        if step is not None:
            step()

    settled = runner.wait_for_quiescent_evidence(rows, quiet_s=3.0, timeout_s=60.0, poll_s=1.0, sleep=sleep, clock=lambda: now[0])
    assert settled["quiescent"] and settled["waited_s"] >= 4.0  # one late write pushed the quiet window out
    # a directory that never settles is reported, not waited on forever
    churn = [0]

    def churning_sleep(seconds):
        now[0] += seconds
        churn[0] += 1
        events.write_text("x" * churn[0])

    now[0] = 0.0
    assert runner.wait_for_quiescent_evidence(rows, quiet_s=3.0, timeout_s=10.0, poll_s=1.0, sleep=churning_sleep, clock=lambda: now[0])["quiescent"] is False
    assert runner.wait_for_quiescent_evidence(tmp_path / "absent", quiet_s=0.0, sleep=sleep, clock=lambda: now[0])["files"] == 0


def test_replicated_engines_are_routed_round_robin(runner, tmp_path):
    import types

    args = types.SimpleNamespace(max_model_len=256, samples_per_prompt=2, seed=42, max_prompt_length=128,
                                 gpu_memory_utilization=0.3, max_num_batched_tokens=512, max_generate_length=8)
    topo = {"trainer": {"TP": 1, "PP": 1, "CP": 1, "dense_DP": 1, "EP": 1},
            "inference": {"TP": 1, "PP": 1, "DP": 1, "EP": 1, "num_engines": 2}}
    ov = runner.overrides_for(args, tmp_path, tmp_path / "t.json", tmp_path, 2, 4, topo=topo)
    assert json_policy(ov) == "round_robin"
    topo["inference"].update(num_engines=1, DP=2)
    assert json_policy(runner.overrides_for(args, tmp_path, tmp_path / "t.json", tmp_path, 2, 4, topo=topo)) == "round_robin"
    topo["inference"].update(num_engines=1, DP=1)
    assert "generator.inference_engine.router_init_kwargs" not in runner.overrides_for(args, tmp_path, tmp_path / "t.json", tmp_path, 2, 4, topo=topo)


def test_wandb_is_online_for_positive_attempt_only(runner, tmp_path):
    from types import SimpleNamespace

    args = SimpleNamespace(
        max_model_len=256, samples_per_prompt=2, seed=42, max_prompt_length=128,
        gpu_memory_utilization=0.3, max_num_batched_tokens=512, max_generate_length=8,
        out=tmp_path, wandb_project="qwen3.5-35b-dapo", case_id="O-C17", attempt_id="O-C17-a03",
    )
    positive = runner.overrides_for(
        args, tmp_path, tmp_path / "train.json", tmp_path, 1, 4,
        data_cfg={"temperature": 0.7},
    )
    assert positive["trainer.logger"] == "wandb"
    assert positive["trainer.project_name"] == "qwen3.5-35b-dapo"
    assert positive["trainer.run_name"] == "O-C17-O-C17-a03"
    assert positive["trainer.algorithm.temperature"] == 0.7
    assert positive["generator.sampling_params.temperature"] == 0.7
    assert "WANDB_API_KEY" not in str(positive)
    negative = runner.overrides_for(args, tmp_path, tmp_path / "train.json", tmp_path / "negative", 1, 4)
    assert negative["trainer.logger"] == "console"
    assert "trainer.project_name" not in negative


def test_attempt_hashes_record_wandb_links_without_following_external_cache(runner, tmp_path):
    import json

    root = tmp_path / "attempt"
    root.mkdir()
    (root / "gate.json").write_text('{"status":"FAIL"}')
    logs = root / "wandb" / "logs"
    logs.mkdir(parents=True)
    external = tmp_path / "shared-cache.log"
    external.write_text("outside the attempt")
    (logs / "debug-core.log").symlink_to(external)
    runner.write_artifact_hashes(root)
    listed = (root / "SHA256SUMS").read_text()
    assert "gate.json" in listed and "SYMLINKS.json" in listed
    assert "debug-core.log" not in listed
    links = json.loads((root / "SYMLINKS.json").read_text())["links"]
    assert links == {"wandb/logs/debug-core.log": str(external)}


def json_policy(overrides):
    import json

    return json.loads(overrides["generator.inference_engine.router_init_kwargs"])["policy"]


def _ep_weight_log(tp=1, *, full=False):
    ep = 2 * tp
    lines = []
    for rank in range(ep):
        lines.append(
            f"[ISOEXEC-WEIGHTS] sent version=ep:1 sha256={'ff' if full else f'a{rank}'} rank={rank} "
            f"layout={'full' if full else 'local'} dst_tp={0 if full else rank % tp}/{1 if full else tp} "
            f"dst_ep={0 if full else rank}/{1 if full else ep}"
        )
        lines.append(
            f"(VLLMServerActor pid={10 + rank // tp}) [ISOEXEC-WEIGHTS] applied version=ep:1 sha256=b{rank} "
            f"pid={100 + rank} source_sha256={'ff' if full else f'a{rank}'} layout={'full' if full else 'local'} "
            f"updated=7 tp={rank % tp}/{tp} pp=0/1 ep={rank}/{ep}"
        )
    return "\n".join(lines)


@pytest.mark.parametrize("tp", [1, 2])
def test_engine_ep_stream_identity_and_coverage(runner, tp):
    parsed = runner.parse_log(_ep_weight_log(tp))["weights"]
    assert parsed[0]["dst_ep"] == [0, 2 * tp]
    assert parsed[1]["ep"] == [0, 2 * tp]
    pairs = runner.weight_sync_pairs(parsed)
    assert pairs[0]["agree"]
    assert runner.weight_ack_coverage(pairs, 2, 1, tp, engine_ep=2 * tp) is True
    # Swapping same-TP workers across DP ranks must fail, including TP=1 (old 0/1 bypass).
    parsed[1]["source"], parsed[2 * tp + 1]["source"] = parsed[2 * tp + 1]["source"], parsed[1]["source"]
    assert not runner.weight_sync_pairs(parsed)[0]["agree"]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "size", "tp_mismatch"])
def test_ep_ack_coverage_refuses_bad_identity(runner, fault):
    parsed = runner.parse_log(_ep_weight_log(2))["weights"]
    if fault == "missing":
        parsed[1].pop("ep", None)
    elif fault == "duplicate":
        parsed[5]["ep"] = [0, 4]
    elif fault == "size":
        parsed[1]["ep"] = [0, 8]
    else:
        parsed[1]["ep"], parsed[3]["ep"] = [1, 4], [0, 4]
    pairs = runner.weight_sync_pairs(parsed)
    assert runner.weight_ack_coverage(pairs, 2, 1, 2, engine_ep=4) is False


def test_full_stream_remains_shared_by_all_ep_workers(runner):
    pairs = runner.weight_sync_pairs(runner.parse_log(_ep_weight_log(2, full=True))["weights"])
    assert pairs[0]["agree"] and not pairs[0]["misdelivered"]
    assert runner.weight_ack_coverage(pairs, 2, 1, 2, engine_ep=4) is True


def test_current_local_log_cannot_drop_ep_identity_or_lie_about_ep_size(runner):
    parsed = runner.parse_log(_ep_weight_log())["weights"]
    parsed[1].pop("ep", None)
    assert not runner.weight_sync_pairs(parsed)[0]["agree"]
    parsed = runner.parse_log(_ep_weight_log())["weights"]
    parsed[1]["ep"] = [0, 4]
    assert not runner.weight_sync_pairs(parsed)[0]["agree"]
