"""First contact of an attempt with the machine, inside the arm's environment, before Ray starts.

Checks that the GPUs are visible and usable, that the stack imports, and that slime (and, for the IsoExec arm,
its train.py and IsoExec) are imported from the given source trees; the Native arm must not be able to import
isoexec at all. Writes what it saw to --out. Exit 5 when a check fails. The source commits are checked by the
run scripts with git, not here.
"""
import argparse
import importlib
import importlib.metadata as md
import importlib.util
import os
import sys

MODULES = {
    "native": ("transformer_engine", "megatron.core", "megatron.training", "sglang", "slime", "gsm8k_verl_reward"),
    "isoexec": ("megatron.core", "megatron.training", "sglang", "torch_memory_saver", "ray", "slime", "train", "isoexec",
                "isoexec.integrations.slime.config", "isoexec.integrations.slime.actor", "isoexec.integrations.slime.megatron",
                "isoexec.runtimes.megatron.factory", "isoexec.runtimes.sglang.registration", "gsm8k_verl_reward"),
}
DISTRIBUTIONS = ("torch", "sglang", "sglang-kernel", "megatron-core", "transformers", "wandb", "ray", "triton",
                 "transformer_engine", "torch_memory_saver", "numpy", "slime")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=sorted(MODULES), required=True)
    parser.add_argument("--expect-gpus", type=int, required=True)
    parser.add_argument("--slime-root", required=True)
    parser.add_argument("--isoexec-root", default="")
    parser.add_argument("--out", required=True)
    opts = parser.parse_args()
    lines, failures = [], []

    def note(text):
        lines.append(text)
        print(text, flush=True)

    import torch

    note(f"python {sys.version.split()[0]} at {sys.executable}")
    note(f"torch {torch.__version__} cuda_build {torch.version.cuda} cuda_available {torch.cuda.is_available()}")
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    note(f"visible GPUs: {count} (expected {opts.expect_gpus})")
    if count != opts.expect_gpus:
        failures.append(f"{count} GPUs visible, expected {opts.expect_gpus}")
    for index in range(count):
        props = torch.cuda.get_device_properties(index)
        torch.zeros(1, device=f"cuda:{index}")  # the device accepts work
        note(f"  cuda:{index} {props.name} {props.total_memory} bytes arch {props.major}.{props.minor}")
    loaded = {}
    for module in MODULES[opts.arm]:
        try:
            loaded[module] = importlib.import_module(module)
            note(f"import {module}: ok ({getattr(loaded[module], '__file__', None)})")
        except BaseException as exc:  # an import can also die on a missing shared library
            note(f"import {module}: FAILED {type(exc).__name__}: {str(exc)[:300]}")
            failures.append(f"import {module}")
    for dist in DISTRIBUTIONS:
        try:
            note(f"{dist}=={md.version(dist)}")
        except md.PackageNotFoundError:
            note(f"{dist}: no distribution")

    def inside(module, root):
        return module in loaded and os.path.realpath(loaded[module].__file__).startswith(os.path.realpath(root) + os.sep)

    note(f"slime imported from {opts.slime_root}: {inside('slime', opts.slime_root)}")
    if not inside("slime", opts.slime_root):
        failures.append("slime is not imported from the given tree")
    if opts.arm == "isoexec":
        note(f"train.py imported from {opts.slime_root}: {inside('train', opts.slime_root)}; "
             f"isoexec imported from {opts.isoexec_root}: {inside('isoexec', opts.isoexec_root)}")
        if not inside("train", opts.slime_root) or not inside("isoexec", opts.isoexec_root):
            failures.append("train.py or isoexec is not imported from the given trees")
    else:
        importable = importlib.util.find_spec("isoexec") is not None
        note(f"isoexec importable in the Native arm: {importable}")
        if importable:
            failures.append("the Native arm can import isoexec")
    note("FIRST_CONTACT=" + ("FAIL: " + "; ".join(failures) if failures else "PASS"))
    with open(opts.out, "w") as stream:
        stream.write("\n".join(lines) + "\n")
    return 5 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
