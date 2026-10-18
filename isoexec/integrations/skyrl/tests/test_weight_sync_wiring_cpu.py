"""CPU coverage for the shared model handshake helpers."""

from __future__ import annotations


import pytest

from isoexec.checks import Refusal
from isoexec.checks.handshake import (
    CheckState,
    attach,
    check,
    handshake,
    process_model,
)
from isoexec.checks.toolchain import toolchain_fingerprint
from isoexec.checks.topology import Topology


class _Stub:
    """A model, as far as the handshake is concerned: something ``attach`` can write on."""


def _state(host: str, *, execution: str = "e" * 64, version: str = "0") -> CheckState:
    return CheckState(
        host=host,
        config="c" * 64,
        execution=execution,
        toolchain=toolchain_fingerprint(host=host),
        topology=Topology(host, "sm90", 1, 1, 1, 1, 1, 1),
        scoring="contracted",
        weight_version=version,
    )


def _pair(**engine_overrides):
    trainer, engine = _Stub(), _Stub()
    attach(trainer, _state("megatron"))
    attach(engine, _state("vllm", **engine_overrides))
    return trainer, engine


def test_the_trainer_stamps_and_the_receiver_judges():
    trainer, engine = _pair()
    init_info = {"contract_handshake": handshake(trainer)}
    assert check(engine, init_info["contract_handshake"])["digests"]["config"] == "c" * 64


def test_a_peer_that_stamped_nothing_refuses():
    _, engine = _pair()
    with pytest.raises(Refusal, match="no handshake message from the peer"):
        check(engine, None)


def test_a_split_execution_digest_refuses_naming_the_field():
    trainer, engine = _pair(execution="f" * 64)
    with pytest.raises(Refusal, match=r"^digests\.execution:"):
        check(engine, handshake(trainer))


def test_the_receiver_answers_and_the_trainer_judges_the_answer():
    """Link 4: the engine's message goes back, and rank 0 runs the same comparison the other way."""
    trainer, engine = _pair()
    reply = handshake(engine)
    assert check(trainer, reply)["digests"]["execution"] == "e" * 64
    attach(engine, _state("vllm", execution="f" * 64))
    with pytest.raises(Refusal, match=r"^digests\.execution:"):
        check(trainer, handshake(engine))


def test_process_model_is_how_a_receiver_finds_the_model_it_has_no_reference_to():
    engine = _Stub()
    attach(engine, _state("vllm"))
    assert process_model() is engine
