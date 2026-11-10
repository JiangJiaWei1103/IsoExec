"""Serve a checkpoint with SGLang, through the native model or SGLang's own model class.

``python -m isoexec.runtimes.sglang.serve --model-path DIR --package isoexec.models.qwen3_5 [--native]
[-- <extra sglang.launch_server args>]``. Both arms take the same server posture (eager, no radix
cache, no chunked prefill, no overlap schedule, same page size and request bound), so a throughput
comparison differs only in the model implementation. ``--native`` is SGLang's built-in model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def launch_args(model_path: str, package: str, *, native: bool, tp: int, pp: int, max_running_requests: int,
                context_length: int) -> tuple[list[str], dict[str, str]]:
    """``sglang.launch_server`` arguments and environment for one arm."""
    from .registration import engine_environment, server_settings

    raw = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    settings = server_settings({"package": package}, raw, max_running_requests=max_running_requests,
                               capture_max_tokens=2 * context_length)
    env = {}
    if native:
        settings.pop("json_model_override_args")
    else:
        env = engine_environment(model_path)
    args = ["--model-path", model_path, "--tp-size", str(tp), "--pp-size", str(pp),
            "--context-length", str(context_length), "--trust-remote-code"]
    for name, value in settings.items():
        if name == "disable_cuda_graph":
            args += ["--cuda-graph-backend-decode", "disabled", "--cuda-graph-backend-prefill", "disabled"]
        elif isinstance(value, bool):
            args += [f"--{name.replace('_', '-')}"] if value else []
        else:
            args += [f"--{name.replace('_', '-')}", str(value)]
    return args, env


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--package", required=True, help="IsoExec author package, e.g. isoexec.models.qwen3_5")
    parser.add_argument("--native", action="store_true", help="serve SGLang's own model class instead")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--max-running-requests", type=int, default=64)
    parser.add_argument("--context-length", type=int, default=4096)
    ns = parser.parse_args(own)
    args, env = launch_args(ns.model_path, ns.package, native=ns.native, tp=ns.tp, pp=ns.pp,
                            max_running_requests=ns.max_running_requests, context_length=ns.context_length)
    os.environ.update(env)
    os.execvp(sys.executable, [sys.executable, "-m", "sglang.launch_server", *args, *extra])


if __name__ == "__main__":
    main()
