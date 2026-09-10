"""L0 (CPU): the registered ``isoexec`` attention backend --- registration, the allow-lists, the hooks.

M7-S1. Three claims, none of which needs a GPU:

1. **Registration is a function call, not an import.** SGLang's model registry imports EVERY module of
   this package looking for ``EntryClass``; a module-scope ``@register_attention_backend`` would need
   ``sglang`` at import time, inside that import loop, and would break A20 for the whole package.
2. **The three allow-lists.** ``ServerArgs`` resolution raises for an ``attention_backend`` outside
   ``DETERMINISTIC_ATTENTION_BACKEND_CHOICES`` and *silently turns the radix cache off* for one outside
   ``RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND``. The second failure mode is the dangerous one:
   it is a warning, not an error, so a missing entry would look like a working deployment with prefix
   caching quietly disabled.
3. **The mirrored tuple in ``install.py`` matches the live list.** The refusal is written against a
   frozen copy so it is CPU-testable without sglang; if upstream's list and ours drift, the refusal is
   answering a question about a world that no longer exists.
"""

from __future__ import annotations

import ast
import inspect

import pytest

from isoexec.runtimes.sglang import attn_backend as AB
from isoexec.runtimes.sglang import install as sgl_install


def test_importing_the_module_registers_nothing_and_imports_no_sglang():
    """A20: the import is inert. Checked at the source, because by the time a test runs, some other
    test may already have called the installer."""
    tree = ast.parse(inspect.getsource(AB))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
            assert not str(mod).startswith("sglang"), f"module-scope import of {mod!r} breaks A20"
        assert not isinstance(node, ast.Expr) or not isinstance(
            node.value, ast.Call
        ), "no module-scope call: importing this module must not register anything"


def test_the_backend_name_is_what_entry_pins_and_install_discharges():
    from isoexec.runtimes.sglang import entry as sgl_entry

    kwargs = {}
    src = inspect.getsource(sgl_entry._engine_kwargs_for_model)
    assert 'kwargs["attention_backend"] = sgl_attn_backend.BACKEND_NAME' in src
    del kwargs
    assert sgl_install.ATTENTION_BACKENDS_WITH_DISCHARGE == (AB.BACKEND_NAME,), (
        "exactly one backend has a discharge, and it is ours: with the backend registered, the "
        "deployment's attention and the model's attention are the same object"
    )
    assert AB.BACKEND_NAME in sgl_install.SGLANG_DETERMINISTIC_ATTENTION_BACKENDS


def test_install_is_idempotent_and_registers_the_factory():
    pytest.importorskip("sglang")
    from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS

    rec = AB.install_attention_backend()
    again = AB.install_attention_backend()
    assert again == rec, "install_attention_backend must be idempotent (it runs in two processes)"
    assert ATTENTION_BACKENDS[AB.BACKEND_NAME] is AB.create_isoexec_attention_backend


def test_the_three_choice_lists_admit_the_backend_after_install():
    pytest.importorskip("sglang")
    from sglang.srt import server_args as sa_mod

    AB.install_attention_backend()
    assert AB.BACKEND_NAME in sa_mod.ATTENTION_BACKEND_CHOICES
    assert (
        AB.BACKEND_NAME in sa_mod.DETERMINISTIC_ATTENTION_BACKEND_CHOICES
    ), "ServerArgs resolution raises ValueError for a deterministic attention_backend outside this list"
    assert AB.BACKEND_NAME in sa_mod.RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND, (
        "a backend outside this list gets disable_radix_cache=True forced on with only a warning -- "
        "S8's radix admission would silently do nothing"
    )
    # NOT extended: the chunked-PREFIX cache reads a KV layout this backend does not implement.
    assert AB.BACKEND_NAME not in sa_mod.CHUNKED_PREFIX_CACHE_SUPPORTED_ATTENTION_BACKENDS


def test_the_mirrored_deterministic_list_matches_upstreams():
    pytest.importorskip("sglang")
    from sglang.srt import server_args as sa_mod

    AB.install_attention_backend()
    assert sorted(sgl_install.SGLANG_DETERMINISTIC_ATTENTION_BACKENDS) == sorted(
        sa_mod.DETERMINISTIC_ATTENTION_BACKEND_CHOICES
    ), (
        "install.SGLANG_DETERMINISTIC_ATTENTION_BACKENDS is a frozen mirror of SGLang's own list so the "
        "refusal is CPU-testable; upstream has changed it and the refusal is now answering the wrong "
        "question"
    )


def test_the_backend_implements_the_hooks_the_pinned_abc_declares():
    """The audit named ``init_forward_metadata_capture_cuda_graph`` /
    ``init_forward_metadata_replay_cuda_graph``. At the PINNED checkout those are gone from the ABC --
    its own docstring says out-of-tree backends "must migrate to
    ``init_forward_metadata_out_graph(fb, in_capture)``" -- so the class implements the pair that
    replaced them. This test is the record of that divergence."""
    pytest.importorskip("sglang")
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

    cls = AB.backend_class()
    assert issubclass(cls, AttentionBackend)
    for name in (
        "forward_extend",
        "forward_decode",
        "init_forward_metadata",
        "init_forward_metadata_out_graph",
        "init_forward_metadata_in_graph",
        "init_cuda_graph_state",
        "get_cuda_graph_seq_len_fill_value",
    ):
        assert name in cls.__dict__, f"{name} must be overridden by this backend"
    # The deprecated pair really is absent upstream, so nothing overrides them here either.
    for gone in ("init_forward_metadata_capture_cuda_graph", "init_forward_metadata_replay_cuda_graph"):
        assert not hasattr(
            AttentionBackend, gone
        ), f"{gone} is back on the pinned ABC; re-read base_attn_backend.py before trusting this backend"
        assert gone not in cls.__dict__

    assert cls.needs_cpu_seq_lens is True  # StepFacts is host-side by design
    assert cls.supports_ragged_verify_graph is False  # A7: no spec decode
    assert cls.supports_full_cuda_graph_chunked_prefix is False


def test_get_cuda_graph_seq_len_fill_value_is_one_not_zero():
    pytest.importorskip("sglang")
    cls = AB.backend_class()
    # 0 would make seqused_k zero on a padded row and varlen_attn_out would read an empty key range.
    assert cls.get_cuda_graph_seq_len_fill_value(object.__new__(cls)) == 1


def test_find_host_refuses_a_model_that_is_not_ours():
    pytest.importorskip("sglang")
    from isoexec.runtimes.sglang.bindings import BindingError

    with pytest.raises(BindingError, match="serves the unified model only"):
        AB.find_host(object())
