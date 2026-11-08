"""Verify both vendored kernel trees against PROVENANCE.json without importing a runtime.
Local checks compare recorded hashes; upstream checks re-render header + ordered substitutions and compare source hashes."""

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


REVIEWED_KEYS = ("distribution", "version", "files", "decision", "reviewed_on", "reason")


def reviewed_problems(doc: dict) -> list[str]:
    """What is wrong with the ``reviewed_upstreams`` records (empty when they are complete)."""
    files = {e["file"] for e in doc["files"]}
    out = []
    for entry in doc.get("reviewed_upstreams", ()):
        label = entry.get("version")
        out += [f"reviewed upstream {label!r} is missing {k!r}" for k in REVIEWED_KEYS if not entry.get(k)]
        if entry.get("decision") != "stay":
            out.append(f"reviewed upstream {label!r}: decision must be 'stay'")
        if entry.get("distribution") != doc["upstream"]["distribution"]:
            out.append(f"reviewed upstream {label!r} names another distribution than the copy's upstream")
        if set(entry.get("files") or ()) != files:
            out.append(f"reviewed upstream {label!r} must cover exactly the vendored files {sorted(files)}")
    return out


def observed_upstream(tree_dir: str, upstream_dir: str | None) -> dict:
    """``{file: sha256 of the upstream file, or None when absent}`` for every vendored file."""
    out = {}
    for entry in load(tree_dir)["files"]:
        up = None if upstream_dir is None else os.path.join(upstream_dir, entry["file"])
        if up is None or not os.path.exists(up):
            out[entry["file"]] = None
            continue
        with open(up, "rb") as fh:
            out[entry["file"]] = hashlib.sha256(fh.read()).hexdigest()
    return out


def reviewed_decision(doc: dict, version: str, observed: dict) -> dict | None:
    """The recorded stay-put review of exactly this upstream build, or None.

    Matches on the installed version AND every file's hash (or absence), so a later build that
    reuses a version string is not covered by an earlier review.
    """
    for entry in doc.get("reviewed_upstreams", ()):
        if entry.get("version") == version and entry.get("files") == observed:
            return entry
    return None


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
