"""The per-host constructors are internal.

Five constructors and four registration helpers carry a leading underscore and are out of their
modules' ``__all__``. The underscore is a statement, and this file is what makes it enforceable: a
new call site that reaches past ``api.py`` for a host's constructor cannot appear without someone
deliberately editing the exemption list below.

Why these particular names. Each one is a function whose SIGNATURE is the host's private business --
``_build_megatron_host_model`` takes eighteen parameters, ``_build_fsdp2_model`` thirteen, and both
change whenever the host's internals do. A framework that binds to them binds to the internals; a
framework that binds to ``api.build`` binds to five named parameters and a closed option table.
"""

from __future__ import annotations

import os

import pytest

ISOEXEC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ISOEXEC_DIR)

#: symbol -> the host package that owns it (relative to the isoexec package). ``None`` means the
#: symbol exists once per engine host and each copy stays inside its own ``runtimes/<host>/``.
INTERNAL = {
    "_build_eager_model": "runtimes/eager",
    "_build_megatron_host_model": "runtimes/megatron",
    "_build_fsdp2_model": "runtimes/fsdp2",
    "_engine_kwargs_for_model": None,
    "_register_model_to_vllm": "runtimes/vllm",
    "_register_model_to_sglang": "runtimes/sglang",
    "_hf_overrides_for": "runtimes/vllm",
    "_isoexec_engine_arg_overrides": "runtimes/vllm",
}

#: Files allowed to NAME an internal constructor from outside its host package, each because it
#: names it as prose or as data rather than calling it. Kept short on purpose: every entry here is a
#: place where the rule has to be re-read by a human.
NAMED_ELSEWHERE = {
    # The surface itself: it is the one caller.
    "isoexec/api.py",
    # The package docstring, which says which names are internal. Saying so is the point.
    "isoexec/__init__.py",
    # A census test whose DATA is (host file, build function, calls it must make) -- it reads the
    # source of each host's build and asserts the packing hook is attached on every path.
    "isoexec/ops/moe/moe_sm90/tests/test_expert_views_attached_cpu.py",
    # This file.
    "isoexec/tests/test_api_internal_cpu.py",
}


def _repo_py_files():
    for base in ("skyrl", "examples"):
        for dirpath, dirnames, filenames in os.walk(os.path.join(REPO, base)):
            dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".git")]
            for f in sorted(filenames):
                if f.endswith(".py"):
                    yield os.path.join(dirpath, f)


@pytest.mark.parametrize("symbol", sorted(INTERNAL))
def test_no_caller_outside_the_host_or_the_api(symbol):
    home = INTERNAL[symbol]
    offenders = []
    for path in _repo_py_files():
        rel = os.path.relpath(path, REPO).replace(os.sep, "/")
        if rel in NAMED_ELSEWHERE:
            continue
        if home is not None and f"isoexec/{home}/" in rel:
            continue
        if home is None and "/isoexec/runtimes/" in rel:
            continue
        with open(path, encoding="utf-8", errors="replace") as fh:
            if symbol in fh.read():
                offenders.append(rel)
    assert not offenders, (
        f"{symbol} is internal to its host (design section 3.0): named from {offenders}. "
        "Reach it through isoexec.api instead -- api.build(host=...) for a "
        "constructor, api.register(host, ...) for a registration + its engine kwargs."
    )


@pytest.mark.parametrize("symbol", sorted(INTERNAL))
def test_the_public_spelling_is_gone(symbol):
    """The old public name must not survive anywhere: an alias kept "for compatibility" is how an
    internal constructor stays public in practice while looking private in the diff."""
    public = symbol[1:]
    offenders = []
    for path in _repo_py_files():
        rel = os.path.relpath(path, REPO).replace(os.sep, "/")
        if rel in NAMED_ELSEWHERE:
            continue
        with open(path, encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh, 1):
                # the internal spelling CONTAINS the public one; only an occurrence not preceded by
                # the underscore is the public spelling.
                for pos in range(len(line)):
                    if line.startswith(public, pos) and (pos == 0 or line[pos - 1] not in "_"):
                        after = pos + len(public)
                        if after < len(line) and (line[after].isalnum() or line[after] == "_"):
                            continue
                        offenders.append(f"{rel}:{i}")
                        break
    assert not offenders, f"the public spelling {public!r} survives at {sorted(set(offenders))[:8]}"


@pytest.mark.parametrize("symbol", sorted(INTERNAL))
def test_not_exported(symbol):
    """Out of every ``__all__`` in the tree. ``__all__`` is what a reader treats as the surface."""
    offenders = []
    for path in _repo_py_files():
        rel = os.path.relpath(path, REPO).replace(os.sep, "/")
        if rel in NAMED_ELSEWHERE:
            continue
        with open(path, encoding="utf-8", errors="replace") as fh:
            src = fh.read()
        if "__all__" not in src:
            continue
        for chunk in src.split("__all__")[1:]:
            head = chunk.split("]", 1)[0]
            if f'"{symbol}"' in head or f"'{symbol}'" in head:
                offenders.append(rel)
    assert not offenders, f"{symbol} is still exported from {offenders}"
