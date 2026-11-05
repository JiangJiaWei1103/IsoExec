"""Project validated ModelContract facts into vLLM constructor arguments."""

from isoexec.compiler.contract.contract import ModelContract
from isoexec.ops.attention.facts import (
    GQAOpFacts,
    MLAOpFacts,
    validate_gqa_op_facts,
    validate_mla_op_facts,
)
from isoexec.runtimes.errors import ProjectionError
from isoexec.runtimes.projection import divide_sharded
from isoexec.schema import col
from isoexec.state.validation import ContractError

_GQA_OP_ID = "attention.core.gqa"
_MLA_OP_ID = "attention.core.mla"


def gqa_constructor_kwargs(contract: ModelContract, module_path: str, *, tp: int) -> dict[str, int | float]:
    """Return vLLM's GQA semantic kwargs; host config and native names stay host-owned."""
    facts = _gqa_facts(contract, module_path, tp=tp)
    num_heads = divide_sharded(facts.num_q_heads, tp, col())
    num_kv_heads = divide_sharded(facts.num_kv_heads, tp, col(units=facts.num_kv_heads))
    if num_heads % num_kv_heads:
        raise ProjectionError(
            f"module_path {module_path!r}: local query heads {num_heads} "
            f"must be divisible by local KV heads {num_kv_heads}"
        )
    kwargs: dict[str, int | float] = {
        "num_heads": num_heads,
        "head_size": facts.head_dim,
        "scale": facts.scale,
        "num_kv_heads": num_kv_heads,
    }
    if facts.v_head_dim != facts.head_dim:
        kwargs["head_size_v"] = facts.v_head_dim
    return kwargs


def mla_constructor_kwargs(contract: ModelContract, module_path: str, *, tp: int) -> dict[str, int | float]:
    """Return vLLM's MLA semantic kwargs; host config and native names stay host-owned."""
    facts = _mla_facts(contract, module_path, tp=tp)
    if facts.num_q_heads % tp:
        raise ProjectionError(f"module_path {module_path!r}: MLA query heads {facts.num_q_heads} must divide tp={tp}")
    return {
        "num_heads": facts.num_q_heads // tp,
        "kv_lora_rank": facts.kv_lora_rank,
        "qk_rope_head_dim": facts.qk_rope_head_dim,
        "scale": facts.scale,
    }


def _gqa_facts(contract: ModelContract, module_path: str, *, tp: int) -> GQAOpFacts:
    if not isinstance(contract, ModelContract):
        raise ProjectionError("GQA projection requires a ModelContract")
    if type(module_path) is not str:
        raise ProjectionError("GQA projection requires module_path to be a string")
    if type(tp) is not int or tp < 1:
        raise ProjectionError(f"GQA ModelContract projection requires tp to be a positive integer, got {tp!r}")

    refs = [ref for ref in contract.state_refs if ref.module_path == module_path]
    if len(refs) != 1:
        raise ProjectionError(f"module_path {module_path!r}: expected exactly one StateRef")
    if refs[0].op_id != _GQA_OP_ID:
        raise ProjectionError(f"module_path {module_path!r}: expected op_id {_GQA_OP_ID!r}, got {refs[0].op_id!r}")
    if module_path not in contract.op_facts:
        raise ProjectionError(f"module_path {module_path!r}: missing GQA op facts")

    facts = contract.op_facts[module_path]
    try:
        validate_gqa_op_facts(facts)
    except ContractError as exc:
        raise ProjectionError(f"module_path {module_path!r}: {exc}") from exc
    return facts


def _mla_facts(contract: ModelContract, module_path: str, *, tp: int) -> MLAOpFacts:
    if not isinstance(contract, ModelContract):
        raise ProjectionError("MLA projection requires a ModelContract")
    if type(module_path) is not str:
        raise ProjectionError("MLA projection requires module_path to be a string")
    if type(tp) is not int or tp < 1:
        raise ProjectionError(f"MLA ModelContract projection requires tp to be a positive integer, got {tp!r}")

    refs = [ref for ref in contract.state_refs if ref.module_path == module_path]
    if len(refs) != 1:
        raise ProjectionError(f"module_path {module_path!r}: expected exactly one StateRef")
    if refs[0].op_id != _MLA_OP_ID:
        raise ProjectionError(f"module_path {module_path!r}: expected op_id {_MLA_OP_ID!r}, got {refs[0].op_id!r}")
    if module_path not in contract.op_facts:
        raise ProjectionError(f"module_path {module_path!r}: missing MLA op facts")

    facts = contract.op_facts[module_path]
    try:
        validate_mla_op_facts(facts)
    except ContractError as exc:
        raise ProjectionError(f"module_path {module_path!r}: {exc}") from exc
    return facts
