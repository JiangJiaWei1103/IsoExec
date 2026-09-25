"""L0 (CPU) -- check 8, rule 3: a refusal must name a field the pinned engine config has.

Scanned against a stub tree, not the shipped one: the shipped runtimes still read their engine
configs through ``getattr(sa, name, default)`` wrappers, and this rule's job in this commit is to
exist and be correct, not to retro-fix them (the count is in the M6 report). It goes hard in CI when
the runtimes are rewritten.
"""

from __future__ import annotations

import os
import textwrap

from isoexec.checks.lint import (
    refusal_field_violations,
    scan_field_reads,
)

STUB = textwrap.dedent(
    '''
    """A stub runtime module."""

    def install_refusals(server_args, vllm_config):
        out = []
        if not server_args.enable_deterministic_inference:
            out.append("deterministic mode must be on")
        if getattr(vllm_config, "enforce_eager", False):
            out.append("enforce_eager is not admissible")
        return out
    '''
)


def _write(tmp_path, body: str):
    root = tmp_path / "isoexec"
    (root / "runtimes" / "vllm").mkdir(parents=True)
    (root / "runtimes" / "vllm" / "stub.py").write_text(body)
    return str(root)


def test_a_defaulted_getattr_over_an_engine_config_is_a_violation(tmp_path):
    root = _write(tmp_path, STUB)
    problems = refusal_field_violations(root, roots=(os.path.join("runtimes", "vllm"),))
    assert any("DEFAULTED REFUSAL FIELD" in p and "enforce_eager" in p for p in problems)


def test_a_plain_attribute_read_is_not_a_violation_by_itself(tmp_path):
    root = _write(tmp_path, STUB)
    problems = refusal_field_violations(root, roots=(os.path.join("runtimes", "vllm"),))
    # `_walk_py` skips a root that is not a directory without raising, so a scan that read nothing
    # reports "not a violation" for the same reason it reports everything else. The stub is written
    # to contain one, so the scan is asserted to have SEEN something before its silence is believed.
    assert problems, "the refusal-field scan produced nothing at all; it read no file"
    assert not any("enable_deterministic_inference" in p and "DEFAULTED" in p for p in problems)


def test_an_unverifiable_run_is_a_failure_not_a_pass(tmp_path):
    """Neither engine wheel is installed in the CPU job, so the rule must say so out loud."""
    from isoexec.checks.lint import _engine_config_fields

    root = _write(tmp_path, STUB)
    problems = refusal_field_violations(root, roots=(os.path.join("runtimes", "vllm"),))
    if _engine_config_fields() is None:
        assert any("UNVERIFIABLE REFUSAL FIELDS" in p for p in problems)
    else:
        # The other branch is not "nothing to check": the fields ARE readable, so the rule must
        # have judged them rather than reported itself unverifiable. Without this the test is a
        # no-op on any machine where an engine wheel happens to be installed.
        assert not any("UNVERIFIABLE REFUSAL FIELDS" in p for p in problems), (
            "the engine config fields are readable here, so the lint must not report itself "
            f"unverifiable: {problems}"
        )


def test_the_scanner_reads_both_forms(tmp_path):
    root = _write(tmp_path, STUB)
    reads = scan_field_reads(os.path.join(root, "runtimes", "vllm", "stub.py"), "runtimes/vllm/stub.py")
    got = {(r.obj, r.field, r.defaulted) for r in reads}
    assert ("server_args", "enable_deterministic_inference", False) in got
    assert ("vllm_config", "enforce_eager", True) in got


def test_native_config_types_are_scoped_and_cover_local_annotations(tmp_path, monkeypatch):
    from isoexec.checks import lint

    source = tmp_path / "native.py"
    source.write_text(textwrap.dedent('''
        def native(cfg: TransformerConfig, opt: "OptimizerConfig"):
            if getattr(cfg, "sequence_parallel", False):
                return opt.optimizer_cpu_offload
            return cfg.sequnce_parallel

        def model(cfg: ModelConfig):
            return cfg.hidden_size, cfg.norm

        def local(router):
            config: TransformerConfig = router.config
            return config.moe_router_fusion
    '''))
    reads = lint.scan_field_reads(str(source), "ops/new_native.py")
    assert {(r.obj, r.field, r.defaulted, r.config_type) for r in reads} == {
        ("cfg", "sequence_parallel", True, "TransformerConfig"),
        ("cfg", "sequnce_parallel", False, "TransformerConfig"),
        ("opt", "optimizer_cpu_offload", False, "OptimizerConfig"),
        ("config", "moe_router_fusion", False, "TransformerConfig"),
    }
    monkeypatch.setattr(lint, "_engine_config_fields", lambda: {
        "TransformerConfig": {"sequence_parallel", "moe_router_fusion"},
        "OptimizerConfig": {"optimizer_cpu_offload"},
    })
    problems = lint._unknown_field_problems(reads)
    assert len(problems) == 1 and "sequnce_parallel" in problems[0]


def test_required_dataclass_fields_are_declared():
    from dataclasses import dataclass

    from isoexec.checks.lint import _declared_fields

    @dataclass
    class Native:
        required: int
        optional: bool = False

    assert {"required", "optional"} <= _declared_fields(Native)
