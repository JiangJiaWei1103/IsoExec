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
