"""Fixed-tree engine SP, with vLLM owning token padding and sampled-row selection."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import json
import os


def requested(vllm_config) -> bool:
    value = ((vllm_config.additional_config or {}).get("isoexec") or {}).get("engine_sp", False)
    if not isinstance(value, bool):
        raise ValueError("additional_config.isoexec.engine_sp must be a bool")
    return value


def _model_refusal(cfg) -> str | None:
    from ...schema import Attn

    if cfg is None or any(not isinstance(mixer, Attn) or mlp.is_moe for mixer, mlp in cfg.layers):
        return "engine SP requires a dense attention-only model; GDN, MLA and MoE are not qualified"
    return None


def configure(kwargs, cfg, *, enabled: bool) -> None:
    """Resolve the model layout and native runner padding together before launch."""
    if not isinstance(enabled, bool):
        raise ValueError("IsoExecConfig.engine_sp must be a bool")
    compilation = dict(kwargs["compilation_config"])
    passes = compilation.get("pass_config") or {}
    if is_dataclass(passes) and not isinstance(passes, type):
        passes = {f.name: getattr(passes, f.name) for f in fields(passes) if f.init}
    if not isinstance(passes, Mapping):
        raise ValueError("compilation_config.pass_config must be a mapping or dataclass")
    passes = dict(passes)
    if not enabled and passes.get("enable_sp"):
        raise ValueError(
            "native enable_sp alone does not enable IsoExec's model layout; set IsoExecConfig.engine_sp=True"
        )
    if enabled:
        degrees = {
            name: kwargs.get(name, 1)
            for name in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            )
        }
        if any(type(value) is not int for value in degrees.values()) or degrees != {
            "tensor_parallel_size": 2,
            "pipeline_parallel_size": 1,
            "data_parallel_size": 1,
            "prefill_context_parallel_size": 1,
            "decode_context_parallel_size": 1,
        }:
            raise ValueError(f"engine SP initially requires TP2 with PP/DP/PCP/DCP1, got {degrees}")
        settings = (kwargs.get("additional_config") or {}).get("isoexec") or {}
        if settings.get("engine_ep", 1) != 1 or kwargs.get("enable_expert_parallel", False):
            raise ValueError("engine SP with EP is not qualified")
        reason = _model_refusal(cfg)
        if reason:
            raise ValueError(reason)
        if compilation["cudagraph_mode"] != "NONE":
            raise ValueError("engine SP initially requires cudagraph_mode=NONE")
        if kwargs.get("enable_prefix_caching", False):
            raise ValueError("engine SP with prefix caching is not qualified")
        if passes.get("fuse_gemm_comms"):
            raise ValueError("engine SP does not enable native async TP fusion")
        if passes.get("sp_min_token_num") not in (None, 1) or isinstance(passes.get("sp_min_token_num"), bool):
            raise ValueError("engine SP currently requires sp_min_token_num=1 (every real forward)")
        passes["sp_min_token_num"] = 1
        passes["fuse_gemm_comms"] = False
    # An implicit native optimization heuristic must never advertise a layout the host did not install.
    passes["enable_sp"] = enabled
    compilation["pass_config"] = passes
    kwargs["compilation_config"] = compilation
    additional = dict(kwargs.get("additional_config") or {})
    settings = dict(additional.get("isoexec") or {})
    if enabled or "engine_sp" in settings:
        if enabled:
            settings["engine_sp"] = True
        else:
            settings.pop("engine_sp")
        additional["isoexec"] = settings
        kwargs["additional_config"] = additional


def install_refusals(vllm_config, cfg) -> list[str]:
    """Check the resolved worker configuration, not just the driver's request."""
    par, comp = vllm_config.parallel_config, vllm_config.compilation_config
    passes = comp.pass_config
    if not requested(vllm_config):
        return ["native SP padding/pass is enabled without the IsoExec engine SP layout"] if passes.enable_sp else []
    reasons = []
    if (
        par.tensor_parallel_size,
        par.pipeline_parallel_size,
        par.data_parallel_size,
        par.prefill_context_parallel_size,
        par.decode_context_parallel_size,
    ) != (2, 1, 1, 1, 1):
        reasons.append("engine SP initially requires resolved TP2 with PP/DP/PCP/DCP1")
    if not passes.enable_sp or passes.sp_min_token_num != 1:
        reasons.append("engine SP requires native V1 runner SP padding with sp_min_token_num=1")
    if int(comp.mode) != 0 or comp.cudagraph_mode.name != "NONE" or passes.fuse_gemm_comms:
        reasons.append("engine SP requires eager fixed-tree execution, no compile/capture/async-TP fusion")
    if vllm_config.cache_config.enable_prefix_caching:
        reasons.append("engine SP with prefix caching is not qualified")
    reason = _model_refusal(cfg)
    if reason:
        reasons.append(reason)
    return reasons


#: The two per-row pre-norms whose OUTPUT token count is the evidence that this rank ran the
#: decoder on its own chunk and not on the whole stream. They are named as module attributes of the
#: decoder row because that is what a component row IS -- ``pre_attn_norm`` and ``pre_mlp_norm`` are
#: ``nn.DecoderBlock``'s own two children, and a forward hook on each is how a HOST observes a
#: component without the component growing a debug seam for it.
NORM_SITES = (("attn.pre_norm", "pre_attn_norm"), ("mlp.pre_norm", "pre_mlp_norm"))


class EngineSequenceParallel:
    """Scatter once before local norms; reconstruct global hidden rows before sampling."""

    def __init__(self, placement):
        from ...ops.collectives.tp_bytes import make_seq_all_gather_replicated, make_seq_scatter

        self.tp, self.rank = placement.tp.size, placement.tp.rank
        self.scatter = make_seq_scatter(placement)
        self.gather = make_seq_all_gather_replicated(placement)
        self._version = None
        self._phases = set()

    def forward(self, surface, hidden, seq, *, actual_tokens, max_query_len, weight_version):
        """The scattered decoder, through the host's own :class:`~isoexec.runtimes.engine_surface.EngineSurface`.

        ``run_rows`` then ``final_norm`` is the same composition the model's own ``forward`` makes,
        and it is spelled through the surface for the reason the surface exists: this is a host
        module, and a host module that reached into ``model.lm`` would be a second place that knows
        what a model's insides are called.
        """
        total = int(hidden.shape[0])
        if hidden.ndim != 2 or total % self.tp:
            raise ValueError(
                f"engine SP needs [padded_tokens, hidden] divisible by TP={self.tp}, got {tuple(hidden.shape)}"
            )
        if actual_tokens is not None and not 0 <= int(actual_tokens) <= total:
            raise ValueError("engine SP actual token count is outside the padded stream")
        chunk = total // self.tp
        phase = "decode" if max_query_len == 1 else "prefill"
        if weight_version != self._version:
            self._version, self._phases = weight_version, set()
        observe = actual_tokens is not None and int(actual_tokens) > 0 and phase not in self._phases
        notes, handles = [], []
        try:
            if observe:
                for row in surface.rows:
                    for site, attribute in NORM_SITES:
                        norm = getattr(row.block, attribute, None)
                        if norm is None:
                            raise ValueError(
                                f"engine SP: decoder row {row.ns} has no {attribute!r}, so this layout cannot "
                                f"see whether the row normalized this rank's token chunk or the whole stream. "
                                f"A row it can drive is one with the two pre-norms nn.DecoderBlock declares"
                            )
                        handles.append(
                            norm.register_forward_hook(
                                lambda _module, _inputs, output, ns=row.ns, site=site: notes.append(
                                    {"layer": ns, "site": site, "tokens": int(output.shape[0])}
                                )
                            )
                        )
            local = surface.final_norm(surface.run_rows(self.scatter(hidden), seq))
        finally:
            # Every hook this call installed comes off on every exit, including the refusal above:
            # a hook left on a shared module would fire on every later forward of this process.
            for handle in handles:
                handle.remove()
        if tuple(local.shape) != (chunk, hidden.shape[1]):
            raise ValueError("engine SP model did not preserve the local residual/norm stream")
        result = self.gather(local)
        if tuple(result.shape) != tuple(hidden.shape):
            raise ValueError("engine SP failed to reconstruct all padded hidden rows")
        if observe:
            if len(notes) != len(NORM_SITES) * len(surface.rows) or any(note["tokens"] != chunk for note in notes):
                raise ValueError("engine SP norms did not execute on every layer's local token chunk")
            print(
                "[ISOEXEC-ENGINE-SP] "
                + json.dumps(
                    {
                        "pid": os.getpid(),
                        "weight_version": weight_version,
                        "phase": phase,
                        "tp": self.tp,
                        "tp_rank": self.rank,
                        "actual_tokens": actual_tokens,
                        "padded_tokens": total,
                        "stream_tokens": chunk,
                        "chunk": [self.rank * chunk, (self.rank + 1) * chunk],
                        "norms": notes,
                        "reconstructed_tokens": int(result.shape[0]),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            self._phases.add(phase)
        return result
