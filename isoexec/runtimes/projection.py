"""Projection rules shared by serving runtimes."""

from collections.abc import Mapping
from dataclasses import dataclass

from isoexec.compiler.contract.contract import ModelContract
from isoexec.ops.gdn.facts import GDNOpFacts, validate_gdn_op_facts
from isoexec.schema import ShardAxis, col
from isoexec.state.validation import ContractError

from .errors import ProjectionError
from .parallel import ShardError, colwise_ranges, ranges_extent


@dataclass(frozen=True)
class ProjectedGDNState:
    """TP-local GDN state geometry consumed by the current serving realizations.

    ``layer_ref`` retains the legacy projection field. Contract projection sets
    it to the authored ``StateRef.module_path``; runtime code supplies native
    names separately and must not derive them from this value.
    """

    layer_ref: str
    conv_shape: tuple[int, int]
    ssm_shape: tuple[int, int, int]
    conv_dtype: str
    ssm_dtype: str
    conv_channels: int
    taps: int
    conv_layout: str
    ssm_axes: tuple[str, str, str]
    local: Mapping[str, int]
    specs: tuple[object, ...]


def divide_sharded(n: int, tp: int, shard: ShardAxis) -> int:
    """Compute a local dimension using the same split or unit-replication policy as sharding."""
    if tp < 1:
        raise ProjectionError(f"tp must be >= 1, got {tp}")
    if shard.kind == "replicated" or tp == 1:
        return n
    try:
        return ranges_extent(colwise_ranges(n, tp, 0, stride=shard.stride, units=shard.units, below_units="replicate"))
    except ShardError as exc:
        raise ProjectionError(str(exc)) from exc


def project_gdn_state(
    contract: ModelContract,
    module_path: str,
    *,
    tp: int,
    conv_layout: str = "DS",
) -> ProjectedGDNState:
    """Project one contract GDN reference into the existing local pool geometry."""
    if not isinstance(contract, ModelContract):
        raise ProjectionError("GDN projection requires a ModelContract")
    if type(module_path) is not str:
        raise ProjectionError("GDN projection requires module_path to be a string")
    if type(tp) is not int or tp < 1:
        raise ProjectionError(f"GDN ModelContract projection requires tp to be a positive integer, got {tp!r}")
    if conv_layout not in ("DS", "SD"):
        raise ProjectionError(f"conv_layout must be 'DS' or 'SD', got {conv_layout!r}")

    refs = [ref for ref in contract.state_refs if ref.module_path == module_path]
    if len(refs) != 1:
        raise ProjectionError(f"module_path {module_path!r}: expected exactly one StateRef")
    ref = refs[0]
    if ref.op_id != "gdn.core":
        raise ProjectionError(f"module_path {module_path!r}: expected op_id 'gdn.core', got {ref.op_id!r}")
    if module_path not in contract.op_facts:
        raise ProjectionError(f"module_path {module_path!r}: missing GDN op facts")
    facts = contract.op_facts[module_path]
    try:
        validate_gdn_op_facts(facts)
    except ContractError as exc:
        raise ProjectionError(f"module_path {module_path!r}: {exc}") from exc
    assert isinstance(facts, GDNOpFacts)

    decls = [decl for decl in contract.state_decls if decl.state_id == ref.state_id]
    if len(decls) != 1:
        raise ProjectionError(
            f"module_path {module_path!r}: expected exactly one StateDecl for state_id {ref.state_id!r}"
        )
    specs = decls[0].specs
    state_spec_by_name = {spec.name: spec for spec in specs}
    required = {"conv_q", "conv_k", "conv_v", "ssm"}
    if len(state_spec_by_name) != len(specs) or set(state_spec_by_name) != required:
        raise ProjectionError(
            f"module_path {module_path!r}: GDN state entries must be exactly {sorted(required)!r}, "
            f"got {sorted(state_spec_by_name)!r}"
        )

    key_heads, value_heads = facts.num_key_heads, facts.num_value_heads
    key_head_dim, value_head_dim = facts.key_head_dim, facts.value_head_dim
    taps = facts.conv_kernel - 1
    expected_shapes = {
        "conv_q": (key_heads, key_head_dim, taps),
        "conv_k": (key_heads, key_head_dim, taps),
        "conv_v": (value_heads, value_head_dim, taps),
        "ssm": (value_heads, key_head_dim, value_head_dim),
    }
    for name, expected_shape in expected_shapes.items():
        spec = state_spec_by_name[name]
        if spec.granularity != "per_request":
            raise ProjectionError(
                f"module_path {module_path!r}, state {name!r}: GDN realization requires per_request state"
            )
        if spec.shape != expected_shape:
            raise ProjectionError(
                f"module_path {module_path!r}, state {name!r}: shape {spec.shape} != {expected_shape}"
            )
        if spec.shard.kind != "col" or spec.shard.dim != 0:
            raise ProjectionError(
                f"module_path {module_path!r}, state {name!r}: GDN realization requires col(dim=0) sharding"
            )

    conv_dtypes = {state_spec_by_name[name].dtype for name in ("conv_q", "conv_k", "conv_v")}
    if len(conv_dtypes) != 1:
        raise ProjectionError(
            f"module_path {module_path!r}: convolution state dtypes disagree: {sorted(conv_dtypes)!r}"
        )
    key_heads_local = divide_sharded(key_heads, tp, col(units=key_heads))
    value_heads_local = divide_sharded(value_heads, tp, col(units=value_heads))
    if value_heads_local % key_heads_local:
        raise ProjectionError(
            f"module_path {module_path!r}: local value heads {value_heads_local} must be divisible by "
            f"local q/k heads {key_heads_local}"
        )
    conv_channels = 2 * key_heads_local * key_head_dim + value_heads_local * value_head_dim
    conv_shape = (conv_channels, taps) if conv_layout == "DS" else (taps, conv_channels)
    return ProjectedGDNState(
        layer_ref=module_path,
        conv_shape=conv_shape,
        ssm_shape=(value_heads_local, value_head_dim, key_head_dim),
        conv_dtype=next(iter(conv_dtypes)),
        ssm_dtype=state_spec_by_name["ssm"].dtype,
        conv_channels=conv_channels,
        taps=taps,
        conv_layout=conv_layout,
        ssm_axes=("num_value_heads", "value_head_dim", "key_head_dim"),
        local={
            "num_key_heads": key_heads_local,
            "num_value_heads": value_heads_local,
            "key_head_dim": key_head_dim,
            "value_head_dim": value_head_dim,
            "conv_kernel": facts.conv_kernel,
        },
        specs=specs,
    )


__all__ = ["ProjectedGDNState", "divide_sharded", "project_gdn_state"]
