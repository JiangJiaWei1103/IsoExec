"""The performance acceptance gate must not silently accept missing or slower measurements."""

import argparse

import pytest

from isoexec.ops.gdn.gdn_cpr_sm90.bench import MANY_PREFILL, MANY_TRAIN, parse_sections, vendor_parity


def row(**updates):
    return dict(site="many_prefill", cpr_graph=0.9, native_graph=1.0, fla_graph=2.0,
                cpr_close=True, **updates)


def test_vendor_parity_uses_faster_vendor_without_rounding():
    data = row()
    assert vendor_parity(data) is None
    assert data["cpr_over_vendor"] == 0.9
    data["cpr_graph"] = 1.000000001
    assert "slower" in vendor_parity(data)
    data["cpr_graph"] = 1.0
    assert vendor_parity(data) is None
    data["fla_graph"] = 0.5
    assert "slower" in vendor_parity(data)


@pytest.mark.parametrize("missing", ["native_graph", "fla_graph", "cpr_graph"])
def test_vendor_parity_rejects_missing_measurements(missing):
    data = row()
    del data[missing]
    assert "missing" in vendor_parity(data)


def test_vendor_parity_rejects_incorrect_outputs():
    data = row()
    data["cpr_close"] = False
    assert "comparison failed" in vendor_parity(data)


def test_vendor_parity_rejects_mode_output_bit_mismatch():
    data = row(cpr_fused_biteq_cpr=False)
    assert "changed output bits" in vendor_parity(data)


@pytest.mark.parametrize("name", ["native_graph", "fla_graph", "cpr_graph"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.0, -1.0])
def test_vendor_parity_rejects_invalid_timings(name, value):
    data = row()
    data[name] = value
    assert "invalid" in vendor_parity(data)


def test_trainer_acceptance_includes_backward_saves():
    data = row()
    data["site"] = "many_train_fwd"
    assert "missing cpr_train" in vendor_parity(data)
    data.update(cpr_train_graph=1.1, cpr_train_close=True, fla_train_graph=2.5)
    assert "slower" in vendor_parity(data)
    assert data["parity_target"] == "cpr_train"
    assert data["cpr_train_over_fla_train"] == 1.1 / 2.5
    data["cpr_train_graph"] = 0.9
    assert vendor_parity(data) is None


@pytest.mark.parametrize("cases", [MANY_PREFILL, MANY_TRAIN])
def test_many_sequence_grid_covers_every_requested_shape(cases):
    expected = {(t, n) for t in (8192, 20480) for n in (16, 32, 64, 128, 256, 512)}
    assert {(t, len(lanes)) for t, lanes in cases} == expected
    assert len(cases) == len(expected)
    assert all(sum(lanes) == t and len(set(lanes)) == 1 for t, lanes in cases)


@pytest.mark.parametrize("selection", ["", "many_typo", "many,", "many_prefill,wrong"])
def test_invalid_section_does_not_silently_skip_requested_rows(selection):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_sections(selection)


def test_explicit_many_section_selectors():
    assert parse_sections("many_prefill,many_train_fwd") == ["many_prefill", "many_train_fwd"]
