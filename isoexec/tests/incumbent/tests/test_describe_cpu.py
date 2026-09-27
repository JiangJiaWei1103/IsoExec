"""Reports show the registry's proof class without modifying digest inputs."""

from isoexec.tests.incumbent.checks import execution_digest
from isoexec.tests.incumbent.bindings import (
    OpBinding,
    OpTable,
    identity,
)


def test_describe_twin_class_is_report_only():
    table = OpTable(
        {
            "attention.core.gqa": OpBinding(
                identity,
                "varlen_custom",
                pins={
                    "num_splits": 1,
                    "flash_impl": "FA3",
                    "kv_dtype": "bf16",
                },
            )
        }
    )
    before = execution_digest(table, {})
    report = table.describe()
    assert report["attention.core.gqa"]["twin_class"] == "attention.varlen_ns1"
    report["attention.core.gqa"]["pins"]["num_splits"] = 7
    assert execution_digest(table, {}) == before
    unregistered = OpTable({"attention.core.gqa": OpBinding(identity, "ref.test")})
    assert unregistered.describe()["attention.core.gqa"]["twin_class"] is None
