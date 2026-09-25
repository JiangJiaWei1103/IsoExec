"""Verify a vendored kernel tree against the upstream it was copied from.

Generic over both vendored trees in this repo (``ops/gdn/gdn_sm90/vendored_fla`` and ``ops/gdn/conv_sm90/vendored``);
it lives here because there is exactly one implementation of the check and duplicating it would
duplicate its bugs. It imports no runtime: the caller supplies the upstream directory, so the
only place that has to touch ``vllm`` is the test, where a deliberate upstream binding is the
sanctioned ``gate`` category of the runtime-import ledger.

Two checks, in increasing strength:

``check_vendored_hashes``
    No runtime needed. Recomputes each vendored file's sha256 and compares it with PROVENANCE.json.
    Catches a hand-edit of a vendored kernel -- which is the one thing vendoring makes easy and
    must never happen silently, since the vendored numerics are what the contract advertises.

``check_against_upstream``
    Needs the upstream source on disk. Recomputes ``header + rewrite(upstream)`` from the recorded
    rules and compares against the vendored text, and re-hashes the upstream file. This is the
    RE-DIFF of kernel-ownership.md 4: run on a schedule it answers "did upstream move under us",
    which is the question a bitwise gate against our own frozen copy can never answer.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field


@dataclass
class TreeReport:
    """What the check found. ``ok`` is the only thing a caller has to look at."""

    tree: str
    upstream: dict
    ok: bool = True
    tampered: list[str] = field(default_factory=list)  # vendored file != recorded hash
    moved: list[str] = field(default_factory=list)  # upstream file != recorded hash
    diverged: list[str] = field(default_factory=list)  # vendored != header+rewrite(upstream)
    missing: list[str] = field(default_factory=list)  # upstream module gone entirely
    checked: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.ok:
            return f"{self.tree}: {len(self.checked)} file(s) match {self.upstream_label()}"
        parts = []
        for label, names in (
            ("HAND-EDITED", self.tampered),
            ("UPSTREAM MOVED", self.moved),
            ("DIVERGED", self.diverged),
            ("UPSTREAM GONE", self.missing),
        ):
            if names:
                parts.append(f"{label}: {', '.join(sorted(names))}")
        return f"{self.tree}: " + " | ".join(parts)

    def upstream_label(self) -> str:
        u = self.upstream
        return f"{u.get('distribution')} {u.get('version')} (commit {u.get('commit')})"


def load(tree_dir: str) -> dict:
    with open(os.path.join(tree_dir, "PROVENANCE.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rewrite(text: str, rules) -> str:
    """The ONLY transformation applied to upstream source. Ordered literal substitutions."""
    for old, new in rules:
        text = text.replace(old, new)
    return text


def render(doc: dict, entry: dict, upstream_text: str) -> str:
    """``header + rewrite(upstream)`` -- what the vendored file must equal, byte for byte."""
    header = doc["header_template"].format(
        module=entry["upstream_module"],
        version=doc["upstream"]["version"],
        scm=doc["upstream"]["scm_version"],
        commit=doc["upstream"]["commit"],
        provenance=doc["provenance_label"],
    )
    return header + rewrite(upstream_text, doc["rewrite_rules"])


def check_vendored_hashes(tree_dir: str) -> TreeReport:
    doc = load(tree_dir)
    rep = TreeReport(tree=doc["provenance_label"].rsplit("/", 1)[0], upstream=doc["upstream"])
    for entry in doc["files"]:
        path = os.path.join(tree_dir, entry["file"])
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        rep.checked.append(entry["file"])
        if _sha(text) != entry["vendored_sha256"]:
            rep.ok = False
            rep.tampered.append(entry["file"])
    return rep


def check_against_upstream(tree_dir: str, upstream_dir: str) -> TreeReport:
    doc = load(tree_dir)
    rep = check_vendored_hashes(tree_dir)
    for entry in doc["files"]:
        up = os.path.join(upstream_dir, entry["file"])
        if not os.path.exists(up):
            rep.ok = False
            rep.missing.append(entry["file"])
            continue
        with open(up, "rb") as fh:
            raw = fh.read()
        if hashlib.sha256(raw).hexdigest() != entry["upstream_sha256"]:
            rep.ok = False
            rep.moved.append(entry["file"])
        with open(os.path.join(tree_dir, entry["file"]), "r", encoding="utf-8") as fh:
            vendored = fh.read()
        if render(doc, entry, raw.decode("utf-8")) != vendored:
            rep.ok = False
            rep.diverged.append(entry["file"])
    return rep


def unified_diff(tree_dir: str, upstream_dir: str, name: str) -> str:
    """The canonical diff for one file: what the vendored copy would become if re-vendored today."""
    import difflib

    doc = load(tree_dir)
    entry = next(e for e in doc["files"] if e["file"] == name)
    with open(os.path.join(upstream_dir, name), "r", encoding="utf-8") as fh:
        want = render(doc, entry, fh.read())
    with open(os.path.join(tree_dir, name), "r", encoding="utf-8") as fh:
        have = fh.read()
    return "".join(
        difflib.unified_diff(
            have.splitlines(keepends=True),
            want.splitlines(keepends=True),
            fromfile=f"vendored/{name}",
            tofile=f"upstream-today/{name}",
        )
    )
