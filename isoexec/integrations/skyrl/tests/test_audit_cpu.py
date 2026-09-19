"""L0 (CPU) -- the pre-update audit gate: it still refuses, and it now says what diverged.

This code path only ever executes when something has already gone wrong, so the diagnostic half is
worth a battery: a refusal that loses the magnitude class costs a multi-hour reproduce to recover it.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.checks import Refusal
from isoexec.integrations.skyrl import audit


@pytest.fixture(autouse=True)
def _dump_to_tmp(monkeypatch, tmp_path):
    """The dump goes to TMPDIR; point it at the test's own directory."""
    monkeypatch.setattr(audit.tempfile, "gettempdir", lambda: str(tmp_path))


def test_exact_zero_passes_and_allocates_nothing():
    assert audit.check_difference(torch.zeros(1024)) is None


def test_any_nonzero_refuses():
    d = torch.zeros(1024)
    d[17] = 1e-9
    with pytest.raises(Refusal, match="exact-zero"):
        audit.check_difference(d)


def test_non_finite_refuses_even_with_no_nonzero_magnitude():
    for bad in (float("nan"), float("inf")):
        d = torch.zeros(8)
        d[3] = bad
        with pytest.raises(Refusal, match="exact-zero") as e:
            audit.check_difference(d)
        assert "NON-FINITE" in str(e.value)


def test_the_refusal_names_the_magnitude_class_in_ulp():
    """One ULP and a structural difference must be distinguishable from the message alone."""
    one_ulp = torch.zeros(4096)
    one_ulp[9] = audit._ULP_AT_ONE
    with pytest.raises(Refusal) as e:
        audit.check_difference(one_ulp)
    assert "1 ULP" in str(e.value) and "1/4096" in str(e.value)

    structural = torch.zeros(4096)
    structural[9] = 0.5
    with pytest.raises(Refusal) as e:
        audit.check_difference(structural)
    ulps = float(0.5 / audit._ULP_AT_ONE)
    assert f"{ulps:.3g} ULP" in str(e.value)


def test_the_refusal_distinguishes_one_sequence_from_a_scattered_operand_class():
    clustered = torch.zeros(4096)
    clustered[100:140] = 1e-7
    with pytest.raises(Refusal) as e:
        audit.check_difference(clustered)
    assert "1 contiguous run(s) spanning flat index 100..139" in str(e.value)

    scattered = torch.zeros(4096)
    scattered[::512] = 1e-7
    with pytest.raises(Refusal) as e:
        audit.check_difference(scattered)
    assert "8 contiguous run(s)" in str(e.value)


def test_the_refusal_carries_the_arch_selection():
    d = torch.zeros(4)
    d[0] = 1e-7
    with pytest.raises(Refusal) as e:
        audit.check_difference(d)
    assert "arch=" in str(e.value) and "norms" in str(e.value)


def test_the_operand_is_dumped_and_reloadable(tmp_path):
    d = torch.zeros(64)
    d[5] = 2.5e-7
    with pytest.raises(Refusal) as e:
        audit.check_difference(d)
    dumps = list(tmp_path.glob("isoexec-audit-refusal-*.pt"))
    assert len(dumps) == 1 and str(dumps[0]) in str(e.value)
    blob = torch.load(dumps[0], weights_only=False)
    assert torch.equal(blob["difference"], d) and "arch=" in blob["composition"]


def test_a_broken_diagnostic_never_replaces_the_refusal(monkeypatch):
    """Fail-closed: the gate's verdict must survive a diagnostic that raises."""
    monkeypatch.setattr(audit, "_forensics", lambda d: 1 / 0)
    d = torch.zeros(4)
    d[0] = 1e-7
    with pytest.raises(Refusal, match="exact-zero") as e:
        audit.check_difference(d)
    assert "diagnostic failed: ZeroDivisionError" in str(e.value)


def test_composition_failure_preserves_known_difference_summary(monkeypatch):
    monkeypatch.setattr(audit, "_composition", lambda: 1 / 0)
    with pytest.raises(Refusal, match="exact-zero") as exc:
        audit.check_difference(torch.tensor([0.0, 0.5]))
    assert "1/2 masked tokens differ" in str(exc.value)
    assert "max=5.000000e-01" in str(exc.value)
    assert "diagnostic failed: ZeroDivisionError" in str(exc.value)


def test_require_comparison_still_refuses_a_missing_operand_or_an_empty_mask():
    with pytest.raises(Refusal, match="requires rollout_logprobs"):
        audit.require_comparison({"rollout_logprobs": None}, torch.zeros(1))
    with pytest.raises(Refusal, match="requires rollout_logprobs"):
        audit.require_comparison({"rollout_logprobs": torch.zeros(1)}, None)
    with pytest.raises(Refusal, match="no trainable response tokens"):
        audit.require_comparison({"rollout_logprobs": torch.zeros(4), "loss_mask": torch.zeros(4)}, torch.zeros(4))


def test_request_tokens_for_mismatch_survive_three_clean_steps(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    client = SimpleNamespace()
    paths = []
    for step in (1, 2, 3, 4):
        audit.begin_requests(client, "run", step)
        audit.record_request(
            client,
            {"token_ids": [1, 2], "request_id": f"external-{step}"},
            {"request_id": "unrelated-response-default", "choices": [{"token_ids": [3, 4]}]},
            f"session-{step}",
        )
        paths.append(
            Path(
                audit.finish_requests(
                    client, request_aliases=[{f"request-{step}": f"external-{step}"}], mismatch=step == 1
                )
            )
        )
    assert (paths[0].parent / "mismatch").exists()
    assert json.loads(paths[0].read_text()) == {
        "request_id": "request-1",
        "external_request_id": "external-1",
        "session_id": "session-1",
        "prompt_token_ids": [1, 2],
        "output_token_ids": [3, 4],
    }
    assert not paths[1].exists()
    assert paths[2].exists() and paths[3].exists()


@pytest.mark.parametrize("aliases", [{}, {"internal-a": "external", "internal-b": "external"}])
def test_request_identity_refuses_missing_or_ambiguous_authoritative_alias(tmp_path, monkeypatch, aliases):
    from types import SimpleNamespace

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    client = SimpleNamespace()
    audit.begin_requests(client, "run", 1)
    audit.record_request(
        client,
        {"token_ids": [1], "request_id": "external"},
        {"request_id": "unrelated-response-default", "choices": [{"token_ids": [2]}]},
        "session",
    )
    with pytest.raises(Refusal, match="engine request identity"):
        audit.finish_requests(client, request_aliases=[aliases])
