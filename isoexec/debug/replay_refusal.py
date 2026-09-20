#!/usr/bin/env python
"""Replay a scoring refusal using its exact trainer checkpoint and forced engine tokens."""

import argparse
import json

from isoexec.debug.refusal.replay import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle")
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--engine-weights", action="store_true")
    parser.add_argument("--bisect", action="store_true")
    parser.add_argument("--with-trace", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--tp", type=int)
    parser.add_argument("--kv-cache-mib", type=int)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
