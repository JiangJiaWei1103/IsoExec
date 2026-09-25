"""Construction-time scaffolding for the isoexec op abstraction.

What is left after M6.3: the registry (which ops exist, which impls each declares, what
inputs each impl takes and which twin class it belongs to), the arch target, and the flag table. The contract build,
its delivery, the obligation ledger, the install fingerprint and the process contract are gone --
``checks/`` compares two RESOLVED compositions instead of comparing each side against an authored
expectation both sides derive from the same source.

``flags.py`` stays for two live jobs and no third: it is the Ray env-forwarding table
(``actor_forwarding_tuple``, read by ``train/utils/utils.py`` and ``inference_engines/utils.py``),
and it is the classification ``checks/toolchain.py`` builds its message from
(``NUMERICS_SWITCHES`` / ``SIDE_LOCAL_SWITCHES``). Nothing at runtime consults it as a gate.

IMPORTING THIS PACKAGE IMPORTS NONE OF ITS MODULES. The re-exports below are resolved lazily
(PEP 562), the way ``isoexec/__init__.py`` resolves its own. That is not tidiness: ``bindings.py``
is the vocabulary ``ops/``, ``common/``, ``nn/``, ``runtimes/`` and ``checks/`` all bind in, and an
eager ``from .arch import ARCH`` here would make every one of those imports pull the arch module in
with it -- which ``nn/tests/test_purity_cpu.py`` measures directly, because constructing a component
on meta must select no architecture and probe no device.
"""

from importlib import import_module

#: Re-exported name -> the module in this package that defines it. Read by :func:`__getattr__`,
#: so a name added to a submodule is added HERE and in ``__all__`` and nowhere else. Keyed by name
#: rather than written as import statements so that the two lists cannot drift: the eager block this
#: replaced named six symbols (``ArchMismatchError``, ``HardwareTarget``, ``assert_homogeneous``,
#: ``TRAINER_SITES``, ``ENGINE_SITES``, ``LM_SITES``) that their modules no longer define, which made
#: ``import isoexec.core`` raise and went unnoticed because nothing imports the package by name.
_EXPORTS = {
    "ANY": "registry",
    "ARCH": "arch",
    "FLAGS": "flags",
    "Flag": "flags",
    "ImplSpec": "registry",
    "NUMERICS_SWITCHES": "flags",
    "OneOf": "registry",
    "OpSpec": "registry",
    "Registry": "registry",
    "RegistryError": "registry",
    "SIDE_LOCAL_SWITCHES": "flags",
    "TWIN_PROOFS": "registry",
    "actor_forwarding_list": "flags",
    "by_disposition": "flags",
    "detect_arch": "arch",
    "latent_split_brain": "flags",
    "malformed_sides": "flags",
    "no_channel_split_brain": "flags",
    "runnable_batteries": "registry",
    "split_brain_report": "flags",
    "wrong_channel_split_brain": "flags",
}


__all__ = [
    # arch
    "ARCH",
    "detect_arch",
    # registry
    "Registry",
    "OpSpec",
    "ImplSpec",
    "ANY",
    "OneOf",
    "RegistryError",
    "TWIN_PROOFS",
    "runnable_batteries",
    # flags
    "FLAGS",
    "Flag",
    "NUMERICS_SWITCHES",
    "SIDE_LOCAL_SWITCHES",
    "actor_forwarding_list",
    "latent_split_brain",
    "no_channel_split_brain",
    "wrong_channel_split_brain",
    "malformed_sides",
    "split_brain_report",
    "by_disposition",
]


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
