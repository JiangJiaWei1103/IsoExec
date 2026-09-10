"""Verify wheel contents and public imports outside the editable checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('wheel', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    output = args.out.resolve()
    if output.is_relative_to('/home/ray/default'):
        raise ValueError('--out must be outside the source workspace')
    source = Path(__file__).resolve().parents[1]
    suffixes = {'.py', '.cu', '.cuh', '.cpp', '.h', '.json', '.yaml', '.txt'}
    checked = 0
    with zipfile.ZipFile(args.wheel) as wheel:
        source_entries = set()
        for path in (source / 'isoexec').rglob('*'):
            if not path.is_file() or path.suffix not in suffixes:
                continue
            name = path.relative_to(source).as_posix()
            source_entries.add(name)
            if wheel.read(name) != path.read_bytes():
                raise AssertionError(f'wheel contains stale bytes: {name}')
            checked += 1
        entries = wheel.namelist()
        packaged_entries = {
            name for name in entries if name.startswith('isoexec/') and Path(name).suffix in suffixes
        }
        if packaged_entries != source_entries:
            raise AssertionError(f'wheel/source file inventory differs: {sorted(packaged_entries ^ source_entries)}')
        assert any(name.endswith('/licenses/LICENSE') for name in entries)
        assert 'isoexec/pinned-wheels/wheels.txt' in entries
        assert any(name.endswith('.cu') for name in entries)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='isoexec-wheel-', dir=output.parent) as temporary:
            wheel.extractall(temporary)
            script = '''
import importlib.abc
from pathlib import Path
import sys
class Boundary(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'skyrl', 'verl', 'vllm', 'sglang', 'megatron'}:
            raise AssertionError('framework imported by public API: ' + fullname)
sys.meta_path.insert(0, Boundary())
import isoexec
assert Path(isoexec.__file__).resolve().is_relative_to(Path.cwd()), isoexec.__file__
assert 'torch' not in sys.modules
from isoexec import build, register, weights, load, names, handshake, check, IsoExecConfig
assert all(callable(f) for f in (build, register, weights, load, names, handshake, check))
assert IsoExecConfig().logprob_bound == 0.0
import torch
assert not torch.cuda.is_initialized()
print('public imports PASS; no frameworks or CUDA initialization')
'''
            env = dict(os.environ, PYTHONPATH=temporary, CUDA_VISIBLE_DEVICES='')
            run = subprocess.run([sys.executable, '-c', script], cwd=temporary, env=env,
                                 check=True, capture_output=True, text=True)
    report = {'GATE': 'PASS', 'wheel': str(args.wheel.resolve()), 'source_files_verified': checked,
              'wheel_sha256': hashlib.sha256(args.wheel.read_bytes()).hexdigest(),
              'public_import_check': run.stdout.strip()}
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
