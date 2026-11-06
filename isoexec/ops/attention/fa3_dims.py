"""Which FA3 forward kernel a (Q/K, V) head-dim pair reaches in the FA3 build ``make setup`` makes.

FA3's dispatcher (hopper/flash_api.cpp, ``run_mha_fwd_constexpr``) walks its head-dim kernels in
order and takes the first one compiled in whose Q/K width covers ``d``. When a kernel is compiled
out, a call falls through to a wider one. That is correct while the chosen kernel's V width still
covers ``dv``, and silently wrong when it does not: a (64, 512) absorbed-MLA call in a build without
the HDIMDIFF64 kernels runs the (256, 256) kernel and leaves V columns 256..511 unwritten.
FA3's own argument checks do not catch it, so every IsoExec entry into the FA3 forward refuses
such a pair here first.

The model reads the installed FA3's own build record (``flash_attn_config.CONFIG``, written by its
setup.py), so it follows whatever FA3 is installed. ``DISABLED_HDIMS``, ``HDIMDIFF64`` and
``HDIMDIFF192`` are the build ``make setup`` makes (``[fa3.build_env]`` in environments/default.toml;
test_fa3_dims_cpu.py keeps them equal), used when that record is unavailable.
"""

from __future__ import annotations

from functools import lru_cache

#: Q/K head-dim kernels compiled out by ``FLASH_ATTENTION_DISABLE_HDIM<n>``.
DISABLED_HDIMS = frozenset({96, 192})
#: Whether the (64, 256) and (64, 512) kernels are built (``FLASH_ATTENTION_DISABLE_HDIMDIFF64`` unset).
HDIMDIFF64 = True
#: Whether the (192, 128) kernel is built (``FLASH_ATTENTION_DISABLE_HDIMDIFF192`` unset).
HDIMDIFF192 = False

_HDIMS = (64, 96, 128, 192, 256)


@lru_cache(maxsize=1)
def installed_build() -> tuple[frozenset[int], bool, bool]:
    """``(disabled head dims, HDIMDIFF64 built, HDIMDIFF192 built)`` of the installed FA3."""
    try:
        from flash_attn_config import CONFIG
        flags = CONFIG["build_flags"]
        disabled = frozenset(h for h in _HDIMS if flags[f"FLASHATTENTION_DISABLE_HDIM{h}"])
        return disabled, not flags["FLASH_ATTENTION_DISABLE_HDIMDIFF64"], not flags["FLASH_ATTENTION_DISABLE_HDIMDIFF192"]
    except (ImportError, KeyError, TypeError):
        return DISABLED_HDIMS, HDIMDIFF64, HDIMDIFF192


def fa3_forward_kernel(d: int, dv: int, build: tuple[frozenset[int], bool, bool] | None = None) -> tuple[int, int] | None:
    """The ``(D, DV)`` kernel FA3's bf16 SM90 forward runs for ``(d, dv)``, or ``None`` if none is built."""
    disabled, diff64, diff192 = build if build is not None else installed_build()
    built = [h for h in _HDIMS if h not in disabled]
    if 64 in built and d <= 64:
        if diff64:
            if dv > 256:
                return (64, 512)
            if dv > 64:
                return (64, 256)
        return (64, 64)
    if 96 in built and d <= 96:
        return (96, 96)
    if 128 in built and d <= 128:
        return (128, 128)
    if 192 in built and d <= 192:
        if diff192 and dv <= 128:
            return (192, 128)
        return (192, 192)
    if 256 in built and d <= 256:
        return (256, 256)
    return None


def require_fa3_forward(d: int, dv: int, *, where: str,
                        build: tuple[frozenset[int], bool, bool] | None = None) -> tuple[int, int]:
    """Return the kernel ``(d, dv)`` runs, refusing a pair the installed FA3 would compute wrongly."""
    kernel = fa3_forward_kernel(d, dv, build)
    if kernel is None or d > kernel[0] or dv > kernel[1]:
        ran = "no kernel" if kernel is None else f"the {kernel} kernel"
        raise RuntimeError(
            f"{where}: the installed FA3 has no forward kernel for Q/K head dim {d} with V head "
            f"dim {dv}; it would run {ran} and return wrong output. Build FA3 with that head dim "
            f"([fa3.build_env] in environments/default.toml)."
        )
    return kernel
