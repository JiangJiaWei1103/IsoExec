#!/usr/bin/env python3
"""Copy quiescent kernel caches privately; no GPU/runtime imports or successful-run claim."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from performance_common import digest, external, write_json

FAMILIES = ('moe', 'gdn', 'norms', 'conv', 'logprobs', 'rope', 'triton', 'pik', 'cuda', 'torch', 'inductor')


def inventory(source):
    entries = [p for family in FAMILIES if (source / family).exists()
               for p in (source / family).rglob('*')]
    if any(p.is_symlink() for p in entries):
        raise ValueError('Selected kernel cache contains a symlink')
    return {str(p.relative_to(source)): digest(p) for p in sorted(entries) if p.is_file()}


def clone(source, out):
    source, out = external(source), external(out)
    target = out / 'build'
    if source.is_relative_to(out) or out.is_relative_to(source) or target.exists():
        raise ValueError('Use separate source and fresh destination cache directories')
    for family in FAMILIES[:6]:
        if not (source / family).is_dir():
            raise ValueError(f'Missing source kernel cache family: {family}')
    before = inventory(source)
    size = sum((source / name).stat().st_size for name in before)
    if shutil.disk_usage(out.parent).free < size + (1 << 30):
        raise OSError('Insufficient independent cache copy space')
    out.mkdir(parents=True, exist_ok=True)
    target.mkdir()
    for family in FAMILIES:
        if (source / family).is_dir():
            shutil.copytree(source / family, target / family, copy_function=shutil.copy2)
    for name, sha in before.items():
        old, new = source / name, target / name
        if (old.stat().st_dev, old.stat().st_ino) == (new.stat().st_dev, new.stat().st_ino) or digest(new) != sha:
            raise ValueError(f'Copy is shared or changed: {name}')
    groups = 0
    for path in sorted((target / 'triton').rglob('__grp__*.json')):
        data = json.loads(path.read_text())
        for key, original in data['child_paths'].items():
            old = Path(original).resolve()
            if not old.is_relative_to(source):
                raise ValueError('Triton group references a different cache')
            relative = str(old.relative_to(source))
            if relative not in before or digest(target / relative) != before[relative]:
                raise ValueError('Triton child was not copied faithfully')
            data['child_paths'][key] = str(target / relative)
        path.write_text(json.dumps(data) + '\n')
        groups += 1
    if inventory(source) != before:
        raise ValueError('Source cache changed during cloning')
    note = {'source': str(source), 'destination': str(target), 'copied_files': len(before),
            'copied_bytes': size, 'relocated_triton_groups': groups, 'source_unchanged': True,
            'independent_inodes': True, 'all_copy_hashes_verified': True,
            'source_manifest_sha256': hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest(),
            'scope': 'Quiescent kernel cache copy only, not evidence its original run succeeded. '
                     'Native cuBLAS helper/libshim deliberately excluded and rebuilt privately before timing. '
                     'Source compatibility and GPU release require separate review.'}
    write_json(out / 'cache-clone.json', note)
    return note


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(clone(args.source_cache, args.out), indent=2))


if __name__ == '__main__':
    main()
