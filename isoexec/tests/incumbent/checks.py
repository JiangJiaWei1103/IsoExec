"""Adapters for the independent historical table oracle used by parity tests."""

from functools import wraps

from isoexec.checks import execution as _execution
from isoexec.checks import engagement as _engagement
from isoexec.checks.execution import (
    COLLECTIVES_PROVIDER,
    NO_MOVEMENT,
    PLACEMENT_SCOPED,
    REFERENCE_PROVIDER,
    SITE_DIGEST_HEX,
    TEST_PROVIDER,
    IllegalInput,
    MissingInput,
    Record,
    SubstitutedImpl,
    UnfilledSlot,
    UnhashablePin,
    UnregisteredImpl,
    diff_per_op,
    diff_per_site,
    per_op_precision_digests,
    records_from_tree,
    twin_class_of,
)
from isoexec.tests.incumbent.bindings import OpTable

TABLE_PROVIDER = "test_oracle"
WHOLE_MODEL_SITE = "*"


def records_from_table(table, *, provider=TABLE_PROVIDER):
    records = []
    for op in table.op_ids():
        binding = table[op]
        records.append(Record(WHOLE_MODEL_SITE, op, binding.impl_id, None, provider, binding.pins))
        for owned_op, impl in sorted(binding.owns.items()):
            records.append(Record(WHOLE_MODEL_SITE, owned_op, impl, None, provider, None))
    return records


def _records(source):
    return records_from_table(source) if isinstance(source, OpTable) else source


def _adapt(fn):
    @wraps(fn)
    def adapted(source, *args, **kwargs):
        return fn(_records(source), *args, **kwargs)

    return adapted


execution_digest = _adapt(_execution.execution_digest)
check_inputs = _adapt(_execution.check_inputs)
per_op_digests = _adapt(_execution.per_op_digests)
per_site_digests = _adapt(_execution.per_site_digests)
bound_impls = _adapt(_engagement.bound_impls)
engagement = _adapt(_engagement.engagement)
baseline = _adapt(_engagement.baseline)
check_engagement = _adapt(_engagement.check_engagement)


def execution_view(source, registry):
    """Compare the oracle's homogeneous op view to each component's actual choice.

    Full production digests retain sites and versions. This helper intentionally
    exposes the historical report shape for old table parity assertions only.
    """
    view = _execution.execution_view(_records(source), registry)
    out = {}
    for op, sites in view.items():
        entries = list(sites.values())
        if any(entry != entries[0] for entry in entries[1:]):
            out[op] = sites
        else:
            out[op] = {key: entries[0][key] for key in ("twin_class", "inputs")}
    return out


__all__ = [
    "COLLECTIVES_PROVIDER",
    "IllegalInput",
    "MissingInput",
    "NO_MOVEMENT",
    "PLACEMENT_SCOPED",
    "REFERENCE_PROVIDER",
    "Record",
    "SITE_DIGEST_HEX",
    "SubstitutedImpl",
    "TABLE_PROVIDER",
    "TEST_PROVIDER",
    "UnfilledSlot",
    "UnhashablePin",
    "UnregisteredImpl",
    "WHOLE_MODEL_SITE",
    "baseline",
    "bound_impls",
    "check_engagement",
    "check_inputs",
    "diff_per_op",
    "diff_per_site",
    "engagement",
    "execution_digest",
    "execution_view",
    "per_op_digests",
    "per_op_precision_digests",
    "per_site_digests",
    "records_from_table",
    "records_from_tree",
    "twin_class_of",
]
