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
