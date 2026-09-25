"""Registry declarations for the logprob head, row selection and SM90 log-softmax.

``logprobs.log_softmax`` registers ``aten_reference`` -- the framework's own row, which is NOT
row-invariant -- alongside ``sm90_online_leaf8_v1``. Both sides must bind the SM90 recipe; a host
that binds the ATen row instead is caught by the execution digest comparing the two bound
tables, not by anything declared here. The recipe has no twin class: trainer and
engine must both bind it, and it claims no bitwise equality with ATen. Its full-row,
sampled and TP-shard paths use the same leaf states and merge, covered by
``tests/test_logprobs_sm90_gpu.py``.

No op id here names an architecture. ``_dispatch._assert_proven`` reads the arch
this recipe was proved on off the family declarations below, so an
``logprobs_sm90.*`` id would be a second name for one recipe -- one that no host
binds and no digest ever sees.

The recipe takes no inputs. ``leaves``, ``strip``, ``lanes`` and the accumulator
decide rounding, but no caller chooses them: they are the module constants below,
which the kernel reads, and they fix which values are summed in which order so that
a row's result is the same whatever the launch geometry or the TP split. Rows per
CTA, grid and graph shape are free, and deliberately absent from here; changing the
row recipe requires a version bump.

``logprobs.head:eager`` takes no inputs either. Its bf16 GEMM and fp32 output
boundary are ``ops/logprobs/spec.py``'s constants -- family-level because the head
has no kernel of its own and each host binds its own GEMM to those same three facts.
``logprobs.lm_head_slice`` groups ``identity`` and ``sampled_rows`` in
``logprobs.row_select``: the runtime selects rows before calling the output head,
and the gate compares the shared rows produced by the same subsequent chain.

Declarations are flat: each impl names its op, and ``Registry.add`` groups them, so this package
joins ``logprobs.log_softmax`` -- an op it shares with the ATen reference below -- without first
asking whether the op exists. Nothing here imports a kernel: reading op metadata must not build or
load the extension.
"""


from ....core.registry import ImplSpec

#: The row's leaf count, the columns one lane consumes per step, and the lanes per leaf. ``csrc/
#: logprobs.cu`` states the same three numbers as ``G``, ``STRIP`` and ``LANES``; a change on
#: either side without the other is a silently different reduction, so both move with a version bump.
LEAVES = 8
STRIP = 8
LANES = 256

#: Leaf states and the row merge accumulate in fp32 (the merge widens to double for the weights).
ACCUM = "fp32"

#: The recipe's identity. ``ops.py`` imports it rather than restating it: the version is the only
#: declared signal that a kernel's rounding schedule changed, and a second copy of that signal is
#: the one drift a reader cannot see.
RECIPE_VERSION = 1
IMPL = "sm90_online_leaf8_v1"
_SM90 = frozenset({"sm90"})

IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(
        op="logprobs.log_softmax",
        impl_id="aten_reference",
        version=1,
        supported_archs=_SM90,
    ),
    ImplSpec(
        op="logprobs.head",
        impl_id="eager",
        version=1,
        supported_archs=_SM90,
    ),
    ImplSpec(
        op="logprobs.lm_head_slice",
        impl_id="identity",
        version=1,
        supported_archs=_SM90,
        twin_class="logprobs.row_select",
    ),
    ImplSpec(
        op="logprobs.lm_head_slice",
        impl_id="sampled_rows",
        version=1,
        supported_archs=_SM90,
        twin_class="logprobs.row_select",
    ),
    # The recipe on the table seam both hosts bind.
    ImplSpec(op="logprobs.log_softmax", impl_id=IMPL, version=RECIPE_VERSION, supported_archs=_SM90),
)
