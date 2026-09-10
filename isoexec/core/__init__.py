"""Construction-time scaffolding for the isoexec op abstraction.

What is left after M6.3: the registry (which ops exist, which impls each declares, what each impl
pins and which twin class it belongs to), the arch target, and the flag table. The contract build,
its delivery, the obligation ledger, the install fingerprint and the process contract are gone --
``checks/`` compares two RESOLVED compositions instead of comparing each side against an authored
expectation both sides derive from the same source.

``flags.py`` stays for two live jobs and no third: it is the Ray env-forwarding table
(``actor_forwarding_tuple``, read by ``train/utils/utils.py`` and ``inference_engines/utils.py``),
and it is the classification ``checks/toolchain.py`` builds its message from
(``NUMERICS_SWITCHES`` / ``SIDE_LOCAL_SWITCHES``). Nothing at runtime consults it as a gate.
"""

from __future__ import annotations

from .arch import (
    ARCH,
    ArchMismatchError,
    HardwareTarget,
    assert_homogeneous,
    detect_arch,
)
from .flags import (
    FLAGS,
    NUMERICS_SWITCHES,
    SIDE_LOCAL_SWITCHES,
    Flag,
    actor_forwarding_list,
    by_disposition,
    latent_split_brain,
    malformed_sides,
    no_channel_split_brain,
    split_brain_report,
    wrong_channel_split_brain,
)
from .registry import (
    ENGINE_SITES,
    INVARIANCE,
    LM_SITES,
    PER_MODEL,
    TRAINER_SITES,
    TWIN_PROOFS,
    ImplSpec,
    OneOf,
    OpSpec,
    Registry,
    RegistryError,
)

__all__ = [
    # arch
    "ARCH",
    "ArchMismatchError",
    "HardwareTarget",
    "assert_homogeneous",
    "detect_arch",
    # registry
    "Registry",
    "OpSpec",
    "ImplSpec",
    "PER_MODEL",
    "OneOf",
    "RegistryError",
    "INVARIANCE",
    "TWIN_PROOFS",
    "TRAINER_SITES",
    "ENGINE_SITES",
    "LM_SITES",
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
