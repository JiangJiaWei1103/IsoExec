"""L0 (CPU) -- the weight-sync seam: the message is stamped, carried, judged, and answered.

Four links, each of which has been broken in this repository at least once:

1. the trainer STAMPS ``init_info.contract_handshake`` with ``checks.handshake.handshake(model)``;
2. the field SURVIVES the transport -- both concrete init infos are dataclasses that get
   ``deepcopy``'d (CUDA IPC) and ``dataclasses.replace``'d (broadcast) on the way to each engine,
   and a non-field instance attribute would be silently dropped by the second;
3. the RECEIVER judges it before the receiver object exists, and a peer that stamped NOTHING is a
   refusal rather than a pass;
4. the receiver ANSWERS with its own message, so the trainer can judge the engine too.

No GPU, no vLLM, no Ray: the models are stubs carrying a ``CheckState``, which is all any of the
four links actually touches.
"""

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


def test_receiver_refuses_payload_without_handshake():
    from types import SimpleNamespace
    from isoexec.integrations.skyrl.receiver import AppliedWeightReceiver
    import torch

    worker = AppliedWeightReceiver()
    worker.model_runner = SimpleNamespace(model=_Stub())
    worker.skyrl_start_weight_update(False)
    with pytest.raises(Refusal, match="no handshake message"):
        worker._skyrl_load_kernel_weights([("lm.a", torch.ones(1, dtype=torch.bfloat16, device="cpu"))])


def test_empty_native_update_cannot_close_the_receiver_bracket():
    from isoexec.integrations.skyrl.receiver import AppliedWeightReceiver

    worker = AppliedWeightReceiver()
    worker.skyrl_start_weight_update(False)
    with pytest.raises(Refusal, match="digests.weights.*no payload"):
        worker.skyrl_finish_weight_update()
    assert worker._skyrl_weight_update_active
