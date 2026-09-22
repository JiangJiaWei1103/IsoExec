"""L0 (CPU) -- what the SM90 engine GDN state machine refuses.

Selecting the SM90 GDN core deletes machinery, not just a kernel: the boundary resync, the fp32 entry
chain, the open-chunk buffers and the chunk-boundary checkpoint store are gone. Several cpr flags
configure exactly that machinery. A launch that sets one of them and is silently admitted believes it
ran a composition nobody wrote, so each is REFUSED by name -- and this file is what makes that a fact
instead of an intention.

No GPU and no vLLM: the judgement is a function of the arch and the environment.
"""

from __future__ import annotations

import pytest

from isoexec.core import flags
from isoexec.ops import _dispatch
from isoexec.ops.gdn.gdn_sm90 import gdn_sm90_state as S


@pytest.fixture(autouse=True)
def _admitted(monkeypatch):
    """The combination the state machine admits; each test then breaks exactly one thing."""
    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    monkeypatch.setenv("ISOEXEC_GDN_KERNEL", "cpr")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_KERNELS", "1")
    for name in ("ISOEXEC_GDN_NATIVE_STATE", "ISOEXEC_GDN_CPR_APC"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(S, "_NOTED", True)  # the once-per-process banner is not under test


def test_the_admitted_combination_is_admitted():
    assert _dispatch.selected("gdn") == "gdn.gdn_sm90"
    S.refuse_incompatible_flags()  # must not raise


def test_a_host_with_no_accelerator_selects_the_cpr_chain(monkeypatch):
    monkeypatch.setattr(_dispatch, "ARCH", "cpu")
    assert _dispatch.selected("gdn") is None


@pytest.mark.parametrize(
    "env,value,expect",
    [
        ("ISOEXEC_GDN_KERNEL", "recurrent", "ISOEXEC_GDN_KERNEL"),
        ("ISOEXEC_GDN_NATIVE_KERNELS", "0", "ISOEXEC_GDN_NATIVE_KERNELS=0"),
        ("ISOEXEC_GDN_NATIVE_STATE", "1", "ISOEXEC_GDN_NATIVE_STATE=1"),
        ("ISOEXEC_GDN_CPR_APC", "1", "ISOEXEC_GDN_CPR_APC"),
        ("ISOEXEC_GDN_CPR_APC", "shared", "ISOEXEC_GDN_CPR_APC"),
    ],
)
def test_a_switch_whose_machinery_is_gone_refuses_by_name(monkeypatch, env, value, expect):
    monkeypatch.setenv(env, value)
    with pytest.raises(RuntimeError) as e:
        S.refuse_incompatible_flags()
    assert expect in str(e.value)
    assert "ops/gdn/gdn_sm90" in str(e.value)


def test_every_refusal_is_reported_in_one_message(monkeypatch):
    """A launch with three bad switches learns about three, not about the first one."""
    monkeypatch.setenv("ISOEXEC_GDN_KERNEL", "recurrent")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_STATE", "1")
    monkeypatch.setenv("ISOEXEC_GDN_CPR_APC", "1")
    with pytest.raises(RuntimeError) as e:
        S.refuse_incompatible_flags()
    text = str(e.value)
    for name in ("ISOEXEC_GDN_KERNEL", "ISOEXEC_GDN_NATIVE_STATE", "ISOEXEC_GDN_CPR_APC"):
        assert name in text


def test_the_selection_is_declared_for_both_hosts_and_compared():
    """The engine half moves no op-table entry, so check 3's resolved-selection map is the only
    split-brain guard."""
    from isoexec.checks.toolchain import NOT_COMPARED, engine_switches

    assert engine_switches(host="vllm")["arch_impls"]["gdn"] == (_dispatch.selected("gdn") or "legacy")
    assert "arch_impls" not in NOT_COMPARED
    for path in ("ISOEXEC_GDN_SM90_BUILD_DIR", "ISOEXEC_GDN_SM90_BUILD_VERBOSE"):
        assert path in flags.SIDE_LOCAL_SWITCHES


def test_the_cpr_class_still_declares_that_it_needs_a_resync():
    """The predicate ``layer_batched_resync`` filters on must be set on BOTH classes, or the filter
    silently skips the class that does need the resync."""
    from isoexec.ops.gdn.gdn_sm90.gdn_cpr_state import CprGDN

    assert CprGDN.needs_boundary_resync is True
    assert S.Sm90GDN.needs_boundary_resync is False
