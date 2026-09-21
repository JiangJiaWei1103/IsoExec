#!/usr/bin/env python3
"""Copy quiescent kernel caches privately; no GPU/runtime imports or successful-run claim."""

import argparse
import json
from pathlib import Path

from cache_copy import clone_cache
from performance_common import external, write_json

FAMILIES = ("moe", "gdn", "norms", "conv", "logprobs", "rope", "triton", "pik", "cuda", "torch", "inductor")


def clone(source, out):
    source, out = external(source), external(out)
    target = out / "build"
    if source.is_relative_to(out) or out.is_relative_to(source) or target.exists():
        raise ValueError("Use separate source and fresh destination cache directories")
    for family in FAMILIES[:6]:
        if not (source / family).is_dir():
            raise ValueError(f"Missing source kernel cache family: {family}")
    copied = clone_cache(source, target, families=FAMILIES)
    groups = copied.pop("relocated_groups")
    verified = copied.pop("all_copied_bytes_verified_before_relocation")
    note = {
        **copied,
        "relocated_triton_groups": len(groups),
        "all_copy_hashes_verified": verified,
        "scope": "Quiescent kernel cache copy only, not evidence its original run succeeded. "
        "Native cuBLAS helper/libshim deliberately excluded and rebuilt privately before timing. "
        "Source compatibility and GPU release require separate review.",
    }
    write_json(out / "cache-clone.json", note)
    return note


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(clone(args.source_cache, args.out), indent=2))


if __name__ == "__main__":
    main()
