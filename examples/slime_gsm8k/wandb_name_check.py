"""Refuse to start when the W&B project already has a run with this attempt's name.

Usage: wandb_name_check.py ENTITY PROJECT NAME. Read-only (public API); the credential is found by W&B through
NETRC and never touched here. Exit 0: the name is unused. Exit 4: a run with that name exists. Exit 3: the
project could not be queried, which also refuses the start (an unchecked name is not a free name).
"""
import sys

import wandb


def main() -> int:
    entity, project, name = sys.argv[1:4]
    try:
        runs = wandb.Api(timeout=30).runs(f"{entity}/{project}", filters={"display_name": name}, per_page=10)
        existing = [run.id for run in runs]
    except Exception as exc:
        print(f"wandb name check: cannot query {entity}/{project}: {type(exc).__name__}: {str(exc)[:300]}")
        return 3
    if existing:
        print(f"wandb name check: REFUSED, {entity}/{project} already has run(s) named {name!r}: {existing}")
        return 4
    print(f"wandb name check: {name!r} is unused in {entity}/{project}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
