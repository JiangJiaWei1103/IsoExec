"""Check hashes and rewrite rules for both vendored kernel trees, with a full re-diff when vLLM is installed.
The scheduled isoexec_vendor_rediff workflow supplies the upstream check; local hash and import checks always run."""

from __future__ import annotations

import importlib.util
import json
import os

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_OPS = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))  # .../isoexec/ops

TREES = {
    "ops/gdn/shared/vendored_fla": os.path.join(_OPS, "gdn", "shared", "vendored_fla"),
    "ops/gdn/conv_sm90/vendored": os.path.join(_OPS, "gdn", "conv_sm90", "vendored"),
}


def _provenance():
    """The shared checker. Imported by path so this test does not depend on the package __init__."""
    from isoexec.ops.gdn.shared.vendored_fla import _provenance as P

    return P


@pytest.mark.parametrize("name", sorted(TREES))
def test_vendored_files_match_their_recorded_hashes(name):
    """A hand-edited vendored kernel is a silent change to our advertised rounding schedule."""
    rep = _provenance().check_vendored_hashes(TREES[name])
    assert rep.ok, (
        f"{rep.summary()}\n"
        "A vendored kernel was edited in place. That is never the right move: it forks the numerics "
        "away from the upstream this copy is gated against, and the bitwise gate "
        "(ops/gdn/shared/tests/gdn_vendor_biteq_gpu.py) will fail next time it runs. Either revert, or "
        "re-vendor from a new upstream commit and update PROVENANCE.json with the whole tree."
    )


@pytest.mark.parametrize("name", sorted(TREES))
def test_no_vendored_file_imports_a_runtime(name):
    """The point of vendoring. `_compat.py` is what absorbs the three utilities upstream reaches for."""
    tree = TREES[name]
    offenders = []
    for entry in os.listdir(tree):
        if not entry.endswith(".py"):
            continue
        with open(os.path.join(tree, entry), "r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                stripped = line.strip()
                if stripped.startswith(("import vllm", "from vllm", "import megatron", "from megatron")):
                    offenders.append(f"{entry}:{lineno}: {stripped}")
    assert not offenders, "vendored tree still binds a runtime:\n  " + "\n  ".join(offenders)


@pytest.mark.parametrize("name", sorted(TREES))
def test_provenance_records_the_upstream_artefact_machine_readably(name):
    doc = _provenance().load(TREES[name])
    up = doc["upstream"]
    for key in ("distribution", "version", "commit", "repo", "package", "owner"):
        assert up.get(key), f"{name}: PROVENANCE.json is missing upstream.{key}"
    assert doc["files"], f"{name}: PROVENANCE.json lists no files"
    for entry in doc["files"]:
        assert entry["upstream_module"].startswith(up["package"] + ".")
        assert len(entry["upstream_sha256"]) == 64 and len(entry["vendored_sha256"]) == 64


@pytest.mark.parametrize("name", sorted(TREES))
def test_every_recorded_rewrite_rule_is_one_that_was_actually_applied(name):
    """Require every rewrite rule to remove its old text and insert its replacement in at least one file."""
    tree = TREES[name]
    doc = _provenance().load(tree)
    bodies = {}
    for entry in doc["files"]:
        with open(os.path.join(tree, entry["file"]), "r", encoding="utf-8") as fh:
            bodies[entry["file"]] = fh.read()
    for old, new in doc["rewrite_rules"]:
        assert not any(old in body for body in bodies.values()), f"{name}: rule {old!r} was not applied"
        assert any(new in body for body in bodies.values()), (
            f"{name}: rule {old!r} -> {new!r} is recorded but its replacement appears nowhere. "
            "A rule that matched nothing must be deleted from PROVENANCE.json, not carried."
        )


def _upstream_dir(package: str) -> str | None:
    try:
        spec = importlib.util.find_spec(package)
    except ModuleNotFoundError:  # a parent package is gone, which find_spec raises rather than returns
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return list(spec.submodule_search_locations)[0]


def _installed_vllm() -> str:
    import importlib.metadata

    return importlib.metadata.version("vllm")


@pytest.mark.parametrize("name", sorted(TREES))
def test_reviewed_upstream_records_are_complete(name):
    problems = _provenance().reviewed_problems(_provenance().load(TREES[name]))
    assert not problems, f"{name}: " + "; ".join(problems)


@pytest.mark.parametrize("name", sorted(TREES))
def test_rediff_against_the_recorded_upstream_commit(name):
    """THE RE-DIFF. Skips without vLLM; the scheduled CI job is where it always runs.

    An upstream build recorded in ``reviewed_upstreams`` (reviewed and declined, matched by version
    and by every file's hash or absence) passes; any other upstream fails or, when its package is
    absent and nobody has reviewed that build, skips.
    """
    tree = TREES[name]
    doc = _provenance().load(tree)
    if importlib.util.find_spec("vllm") is None:
        pytest.skip("vLLM not installed; the scheduled re-diff job runs this on an image that has it")
    upstream_dir = _upstream_dir(doc["upstream"]["package"])
    reviewed = _provenance().reviewed_decision(
        doc, _installed_vllm(), _provenance().observed_upstream(tree, upstream_dir)
    )
    if reviewed is not None:
        tamper = _provenance().check_vendored_hashes(tree)
        assert tamper.ok, tamper.summary()
        return
    if upstream_dir is None:
        pytest.skip(
            f"{doc['upstream']['package']} not importable in vLLM {_installed_vllm()}, and no "
            "reviewed_upstreams entry records that build; this SKIP is not a pass"
        )

    rep = _provenance().check_against_upstream(tree, upstream_dir)
    if rep.ok:
        return
    diffs = []
    for fname in sorted(set(rep.moved) | set(rep.diverged)):
        diffs.append(_provenance().unified_diff(tree, upstream_dir, fname))
    raise AssertionError(
        f"{rep.summary()}\n\n"
        f"The vendored copy no longer reproduces from {rep.upstream_label()}.\n"
        "This is NOT automatically a bug -- it is the trigger the design asks for. Decide:\n"
        "  * upstream moved and we want the change -> re-vendor, re-run the bitwise gate against\n"
        "    the NEW upstream, and expect a `# digest-bump:` if any impl id or pinned constant\n"
        "    moves (kernel-ownership.md 5.6);\n"
        "  * upstream moved and we do not want the change -> record that decision in\n"
        "    PROVENANCE.json by bumping the recorded commit only after reviewing the diff below;\n"
        "  * the installed vLLM is simply a different build from the one this copy was taken at\n"
        "    -> the copy is fine, the environment is not the pinned one.\n\n" + "\n".join(diffs)
    )


def test_the_two_trees_do_not_disagree_about_their_upstream():
    """Both copies come from ONE vLLM build. Two commits would mean two different Tritons agreed to."""
    docs = {name: _provenance().load(path) for name, path in TREES.items()}
    commits = {name: d["upstream"]["commit"] for name, d in docs.items()}
    assert len(set(commits.values())) == 1, (
        f"vendored trees taken from different upstream commits: {commits}. The GDN forward runs "
        "conv.short and gdn.core back to back; gating them against two upstreams gates nothing."
    )
    versions = {d["upstream"]["version"] for d in docs.values()}
    assert len(versions) == 1, f"vendored trees taken from different vLLM versions: {versions}"


def test_provenance_json_is_valid_json_with_a_readme():
    for name, path in TREES.items():
        with open(os.path.join(path, "PROVENANCE.json"), "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        assert doc.get("_README"), f"{name}: PROVENANCE.json has no _README explaining what it is for"
