"""The tiny Qwen-shaped GDN and dense-MLP rows the nn tier's CPU proofs are written against.

Both sides of every parity test are built from ONE description, so a case cannot drift into
comparing two different rows: :func:`spec` / :func:`mlp_spec` are the schema rows the incumbent
compositions take, and :func:`component` / :func:`mlp_component` are the constructors the nn tier
exposes, and each pair reads the same keywords.

It is a separate module from ``_fixtures`` (the softmax-attention row) rather than an extension of
it, and it borrows that module's comparator and weight mirror instead of restating them: one
spelling of "are these bits equal" across every proof in the tier.
"""

from __future__ import annotations

from isoexec.nn.gdn import GDN
from isoexec.nn.mlp import MLP
from isoexec.schema import GDN as GdnSpec
from isoexec.schema import Axis, Mlp, ModelConfig, Placement
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.tests.incumbent.gdn import GDN as CommonGDN
from isoexec.tests.incumbent.mlp import Mlp as CommonMlp

from ._fixtures import GROUP, bits, mirror_weights  # noqa: F401  (re-exported for the proof files)

#: The tiny Qwen3.5 linear shape (``models/qwen3_5_35b_a3b/config.py::_TINY_TEXT_COMMON``): 4 key
#: heads over 8 VALUE heads at head_dim 32, conv kernel 4. ``value_heads != key_heads`` is the
#: shipped geometry, not an edge case, and it is what makes the segmented conv axis load-bearing.
HIDDEN = 256
KEY_HEADS = 4
VALUE_HEADS = 8
KEY_HEAD_DIM = 32
VALUE_HEAD_DIM = 32
CONV_KERNEL = 4
INTERMEDIATE = 512
EPS = 1e-6
NS = "lm.layers.0"
SITE = f"{NS}.mixer"
MLP_SITE = f"{NS}.mlp"


def spec(
    *,
    key_heads: int = KEY_HEADS,
    value_heads: int = VALUE_HEADS,
    key_head_dim: int = KEY_HEAD_DIM,
    value_head_dim: int = VALUE_HEAD_DIM,
    conv_kernel: int = CONV_KERNEL,
) -> GdnSpec:
    return GdnSpec(
        num_key_heads=key_heads,
        num_value_heads=value_heads,
        key_head_dim=key_head_dim,
        value_head_dim=value_head_dim,
        conv_kernel=conv_kernel,
    )


def mlp_spec(*, intermediate: int = INTERMEDIATE) -> Mlp:
    return Mlp(intermediate_size=intermediate)


def config(row: GdnSpec, mlp: Mlp | None = None) -> ModelConfig:
    """A one-row model around ``row`` -- what ``isoexec/tests/incumbent/`` needs to construct the incumbent mixer."""
    return ModelConfig(
        model_id="tiny_gdn",
        hidden=HIDDEN,
        vocab=2048,
        padded_vocab=2048,
        rms_eps=EPS,
        layers=((row, mlp or mlp_spec()),),
    )


def incumbent(row: GdnSpec, *, device: str = "meta") -> CommonGDN:
    """``common.GDN`` over the plain-torch reference table -- the parity oracle."""
    return CommonGDN(config(row), row, NS, reference_table(), device)


def component(row: GdnSpec, *, device: str = "meta") -> GDN:
    """``nn.GDN`` with the same configuration, spelled as the constructor spells it.

    ``row.chunk_size`` is deliberately NOT forwarded: it is the cpr kernel's pin, the constructor
    does not take it, and that is the asymmetry this fixture exists to make visible.
    """
    return GDN(
        hidden=HIDDEN,
        key_heads=row.num_key_heads,
        value_heads=row.num_value_heads,
        key_head_dim=row.key_head_dim,
        value_head_dim=row.value_head_dim,
        conv_kernel=row.conv_kernel,
        out_norm=row.out_norm,
        eps=EPS,
        device=device,
    )


def mlp_incumbent(row: Mlp, *, device: str = "meta") -> CommonMlp:
    """``common.Mlp`` over the plain-torch reference table."""
    return CommonMlp(config(spec(), row), row, NS, reference_table(), device)


def mlp_component(row: Mlp, *, device: str = "meta") -> MLP:
    return MLP(hidden=HIDDEN, intermediate=row.intermediate_size, activation=row.activation, device=device)


def placement(tp: int = 1, rank: int = 0, *, side: str = "trainer", cp: int = 1) -> Placement:
    """A ``Placement`` at the TP (and CP) degree under test; every other axis is 1."""
    one = Axis(1, 0, None)
    tp_axis = Axis(tp, rank, GROUP if tp > 1 else None)
    return Placement(
        tp=tp_axis,
        ep=one,
        dp=one,
        pp=one,
        etp=tp_axis if tp > 1 else one,
        cp=Axis(cp, 0, GROUP if cp > 1 else None),
        side=side,
        leaves=8,
    )
