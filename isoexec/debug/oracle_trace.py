"""Golden-oracle tracing: record every stage of a Megatron GPTModel forward as tensors + sha256.

This is the "freeze the oracle" layer of the core_model refactor. Unlike :mod:`.trace` (which
digests regions on-device into a JSONL stream for large runs), an oracle trace is small and exact:
every hooked output is copied to the CPU, saved as a ``.pt`` file, and indexed by the sha256 of its
raw bytes, so a later implementation can be checked stage by stage -- and the first diverging stage
named -- without re-deriving anything.

Layout of a trace directory::

    <dir>/index.json     {"order": [...], "entries": {name: {file, shape, dtype, sha256, note}}, "meta": {...}}
    <dir>/<name>.pt      one tensor per entry (``torch.save`` of a CPU tensor)

Names are hierarchical and stable: ``embedding``, ``layer3.self_attention``, ``layer3``,
``final_norm``, ``logits_fp32``, ``token_logprobs``, and per-sequence slices ``<name>.seq<k>``. The
per-sequence slices are what a batch-invariance witness compares, because two batches that pack the
same sequences in a different order have different full tensors but identical slices.

Importing this module has no side effects beyond ``import torch``.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

INDEX_FILE = "index.json"
FORMAT_VERSION = 1

# Sub-stage modules of a Megatron ``TransformerLayer`` whose outputs are recorded when present.
LAYER_SUBSTAGES: Tuple[str, ...] = ("input_layernorm", "self_attention", "pre_mlp_layernorm", "mlp")


# -- digesting -------------------------------------------------------------------------------------


def tensor_sha256(t: torch.Tensor) -> str:
    """sha256 of the tensor's raw little-endian bytes (contiguous, on the CPU).

    The digest covers only the bytes; dtype and shape are stored beside it in the index so two
    tensors with equal bytes but different shapes are still told apart by the index entry.
    """
    c = t.detach()
    if c.device.type != "cpu":
        c = c.cpu()
    c = c.contiguous()
    if c.dtype == torch.bfloat16:
        # bf16 has no numpy dtype; view the bytes as int16 first.
        c = c.view(torch.int16)
    return hashlib.sha256(c.numpy().tobytes()).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# -- tensor extraction -----------------------------------------------------------------------------


def iter_tensors(out, prefix: str = "") -> Iterable[Tuple[str, torch.Tensor]]:
    """Flatten a module output (tensor / tuple / list / dict / None) into ``(suffix, tensor)`` pairs.

    A bare tensor yields ``("", t)``; a tuple yields ``(".0", t0)``, ``(".1", t1)`` ...; ``None``
    elements are skipped. This is what Megatron layers return: ``(hidden_states, context)`` from a
    TransformerLayer, ``(out, bias)`` from attention/MLP.
    """
    if out is None:
        return
    if torch.is_tensor(out):
        yield prefix, out
        return
    if isinstance(out, (tuple, list)):
        for i, o in enumerate(out):
            yield from iter_tensors(o, f"{prefix}.{i}")
        return
    if isinstance(out, dict):
        for k, o in out.items():
            yield from iter_tensors(o, f"{prefix}.{k}")
        return


def per_sequence_slices(t: torch.Tensor, cu_seqlens: Sequence[int], seq_dim: int) -> List[torch.Tensor]:
    """Split a packed (thd) tensor along ``seq_dim`` at ``cu_seqlens`` boundaries."""
    out = []
    for i in range(len(cu_seqlens) - 1):
        a, b = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        out.append(t.narrow(seq_dim, a, b - a))
    return out


# -- recorder --------------------------------------------------------------------------------------


class OracleRecorder:
    """Collect named tensors (from hooks or explicit ``add``) and write them as an indexed trace.

    ``seq_layout=(cu_seqlens, seq_dim, seq_ids)`` makes every recorded packed tensor also emit its
    per-sequence slices as ``<name>.seq<id>``, keyed by the caller's sequence id (so a permuted batch
    records the same keys).
    """

    def __init__(self, out_dir: str, *, keep_tensors: bool = True) -> None:
        self.out_dir = out_dir
        self.keep_tensors = keep_tensors
        self.order: List[str] = []
        self.entries: Dict[str, dict] = {}
        self.tensors: Dict[str, torch.Tensor] = {}
        self.meta: Dict[str, object] = {}
        self._handles: list = []
        self._seq_layout: Optional[Tuple[List[int], int, List[int]]] = None
        self._call_counts: Dict[str, int] = {}

    # -- explicit records --

    def set_seq_layout(self, cu_seqlens: Sequence[int], seq_dim: int, seq_ids: Sequence[int]) -> None:
        self._seq_layout = ([int(x) for x in cu_seqlens], int(seq_dim), [int(x) for x in seq_ids])

    def add(self, name: str, t: torch.Tensor, *, note: str = "", slices: bool = False) -> str:
        """Record ``t`` under ``name`` (a CPU clone). Returns the sha256. ``slices`` also records
        per-sequence slices when a seq layout is set and the tensor's seq axis matches it."""
        if name in self.entries:
            raise KeyError(f"oracle trace already has an entry named {name!r}")
        c = t.detach()
        if c.device.type != "cpu":
            c = c.cpu()
        c = c.contiguous().clone()
        digest = tensor_sha256(c)
        self.entries[name] = {
            "file": f"{name}.pt",
            "shape": list(c.shape),
            "dtype": str(c.dtype).replace("torch.", ""),
            "sha256": digest,
            "note": note,
        }
        self.order.append(name)
        if self.keep_tensors:
            self.tensors[name] = c
        else:
            os.makedirs(self.out_dir, exist_ok=True)
            torch.save(c, os.path.join(self.out_dir, f"{name}.pt"))
        if slices and self._seq_layout is not None:
            cu, dim, ids = self._seq_layout
            if c.dim() > dim and c.shape[dim] == cu[-1]:
                for sid, s in zip(ids, per_sequence_slices(c, cu, dim)):
                    self.add(f"{name}.seq{sid}", s, note=f"per-sequence slice of {name}")
        return digest

    def add_output(self, name: str, out, *, note: str = "", slices: bool = True) -> None:
        """Record every tensor of a module output under ``name`` (+ ``.i`` for tuple members)."""
        pairs = list(iter_tensors(out))
        if not pairs:
            self.entries[name] = {
                "file": None,
                "shape": None,
                "dtype": None,
                "sha256": None,
                "note": f"no tensor output ({type(out).__name__})",
            }
            self.order.append(name)
            return
        if len(pairs) == 1:
            self.add(name, pairs[0][1], note=note, slices=slices)
            return
        for suffix, t in pairs:
            self.add(f"{name}{suffix}", t, note=note, slices=slices)

    # -- hooks --

    def _hook(self, name: str, slices: bool = True) -> Callable:
        def fn(_module, _inputs, output):
            n = self._call_counts.get(name, 0)
            self._call_counts[name] = n + 1
            # A module called twice in one pass (e.g. activation recompute) gets a call suffix so
            # neither record is lost and the duplicate is visible in the index.
            key = name if n == 0 else f"{name}#call{n}"
            self.add_output(key, output, slices=slices)

        return fn

    def hook_module(self, module: torch.nn.Module, name: str, *, slices: bool = True) -> None:
        self._handles.append(module.register_forward_hook(self._hook(name, slices)))

    def hook_gpt_model(self, gpt: torch.nn.Module, *, substages: Sequence[str] = LAYER_SUBSTAGES) -> int:
        """Hook a Megatron ``GPTModel``: embedding, every decoder layer (+ substages), final norm,
        and the model output (logits). Returns the number of hooks installed."""
        n0 = len(self._handles)
        emb = getattr(gpt, "embedding", None)
        if emb is not None:
            self.hook_module(emb, "embedding")
        decoder = getattr(gpt, "decoder", None)
        if decoder is None:
            raise AttributeError("hook_gpt_model: model has no .decoder (pass the unwrapped GPTModel)")
        for i, layer in enumerate(decoder.layers):
            for sub in substages:
                m = getattr(layer, sub, None)
                if isinstance(m, torch.nn.Module) and not type(m).__name__.startswith("IdentityOp"):
                    self.hook_module(m, f"layer{i}.{sub}")
            self.hook_module(layer, f"layer{i}")
        fln = getattr(decoder, "final_layernorm", None)
        if isinstance(fln, torch.nn.Module):
            self.hook_module(fln, "final_norm")
        self.hook_module(gpt, "model_output", slices=False)
        return len(self._handles) - n0

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    # -- output --

    def write(self, extra_meta: Optional[dict] = None) -> dict:
        os.makedirs(self.out_dir, exist_ok=True)
        if self.keep_tensors:
            for name, t in self.tensors.items():
                torch.save(t, os.path.join(self.out_dir, self.entries[name]["file"]))
        meta = dict(self.meta)
        if extra_meta:
            meta.update(extra_meta)
        index = {"v": FORMAT_VERSION, "order": list(self.order), "entries": self.entries, "meta": meta}
        write_index(self.out_dir, index)
        return index


# -- index io --------------------------------------------------------------------------------------


def write_index(out_dir: str, index: dict) -> str:
    path = os.path.join(out_dir, INDEX_FILE)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(index, fh, indent=1, sort_keys=False)
    os.replace(tmp, path)
    return path


def load_index(trace_dir: str) -> dict:
    with open(os.path.join(trace_dir, INDEX_FILE)) as fh:
        return json.load(fh)


def load_tensor(trace_dir: str, name: str) -> torch.Tensor:
    idx = load_index(trace_dir)
    return torch.load(os.path.join(trace_dir, idx["entries"][name]["file"]), map_location="cpu")


def digest_table(index: dict, keys: Optional[Iterable[str]] = None, width: int = 16) -> str:
    """A short text table ``name  shape  dtype  sha256[:width]`` for the log."""
    names = list(keys) if keys is not None else index["order"]
    rows = []
    for n in names:
        e = index["entries"].get(n)
        if e is None:
            continue
        rows.append(
            (n, "x".join(map(str, e["shape"])) if e["shape"] else "-", e["dtype"] or "-", (e["sha256"] or "-")[:width])
        )
    w0 = max((len(r[0]) for r in rows), default=4)
    w1 = max((len(r[1]) for r in rows), default=5)
    w2 = max((len(r[2]) for r in rows), default=5)
    return "\n".join(f"{r[0]:<{w0}}  {r[1]:>{w1}}  {r[2]:<{w2}}  {r[3]}" for r in rows)


# -- comparison ------------------------------------------------------------------------------------


def _tensor_diff_summary(a: torch.Tensor, b: torch.Tensor) -> str:
    if a.shape != b.shape:
        return f"shape {list(a.shape)} vs {list(b.shape)}"
    if a.dtype != b.dtype:
        return f"dtype {a.dtype} vs {b.dtype}"
    if a.is_floating_point():
        af, bf = a.float(), b.float()
        neq = (af != bf) & ~(torch.isnan(af) & torch.isnan(bf))
        n = int(neq.sum())
        if n == 0:
            return "bytes differ but values equal (e.g. -0.0 vs 0.0 or NaN payload)"
        d = (af - bf).abs()
        d = torch.where(torch.isnan(d), torch.zeros_like(d), d)
        first = int(neq.flatten().nonzero()[0]) if n else -1
        return f"{n}/{a.numel()} elements differ, max|diff|={float(d.max()):.6g}, first differing flat index={first}"
    neq = a != b
    n = int(neq.sum())
    first = int(neq.flatten().nonzero()[0]) if n else -1
    return f"{n}/{a.numel()} elements differ, first differing flat index={first}"


def compare_traces(
    a_dir: str,
    b_dir: str,
    *,
    keys: Optional[Iterable[str]] = None,
    key_map: Optional[Callable[[str], Optional[str]]] = None,
    load_diffs: bool = True,
    quiet: bool = False,
) -> dict:
    """Compare two oracle traces by sha256, in ``a``'s recorded order; report the first divergence.

    ``keys`` restricts the comparison; ``key_map(name_in_a) -> name_in_b`` (None = skip) lets a
    caller compare across a renaming (e.g. ``logits_fp32`` in a grad pass against the same key in a
    no-grad pass). Returns ``{"match": bool, "compared": n, "first_divergence": name|None,
    "divergences": [...], "missing_in_b": [...]}``. When ``load_diffs`` is set, the first diverging
    tensor pair is loaded and a value-level summary is added.
    """
    ia, ib = load_index(a_dir), load_index(b_dir)
    names = list(keys) if keys is not None else ia["order"]
    compared, divergences, missing = 0, [], []
    for name in names:
        ea = ia["entries"].get(name)
        if ea is None:
            continue
        bname = key_map(name) if key_map else name
        if bname is None:
            continue
        eb = ib["entries"].get(bname)
        if eb is None:
            missing.append(name)
            continue
        compared += 1
        if ea["sha256"] != eb["sha256"] or ea["shape"] != eb["shape"] or ea["dtype"] != eb["dtype"]:
            divergences.append((name, bname))
    first = divergences[0][0] if divergences else None
    result = {
        "match": not divergences,
        "compared": compared,
        "first_divergence": first,
        "divergences": [d[0] for d in divergences],
        "missing_in_b": missing,
    }
    if divergences and load_diffs:
        an, bn = divergences[0]
        try:
            ta = torch.load(os.path.join(a_dir, ia["entries"][an]["file"]), map_location="cpu")
            tb = torch.load(os.path.join(b_dir, ib["entries"][bn]["file"]), map_location="cpu")
            result["first_divergence_detail"] = _tensor_diff_summary(ta, tb)
        except Exception as e:  # noqa: BLE001 -- a summary failure must not hide the divergence itself
            result["first_divergence_detail"] = f"(could not load tensors: {type(e).__name__}: {e})"
    if not quiet:
        if result["match"]:
            print(f"[oracle-compare] MATCH: {compared} entries identical ({a_dir} vs {b_dir})", flush=True)
        else:
            print(
                f"[oracle-compare] DIVERGE at {first!r} ({len(divergences)} of {compared} entries differ): "
                f"{result.get('first_divergence_detail', '')}",
                flush=True,
            )
        if missing:
            print(f"[oracle-compare] {len(missing)} entries of A absent in B (first: {missing[0]!r})", flush=True)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m ...debug.oracle_trace A_DIR B_DIR [--keys k1,k2]`` -> exit 0 on match, 2 on divergence."""
    import argparse

    ap = argparse.ArgumentParser(description="compare two oracle trace directories by sha256")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--keys", default=None, help="comma-separated subset of entry names")
    ap.add_argument("--table", action="store_true", help="also print A's digest table")
    args = ap.parse_args(argv)
    if args.table:
        print(digest_table(load_index(args.a)))
    res = compare_traces(args.a, args.b, keys=args.keys.split(",") if args.keys else None)
    return 0 if res["match"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
