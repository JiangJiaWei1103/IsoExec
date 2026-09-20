"""CPU-only standard-library fixtures; no imports of Torch or runtime packages."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# The standalone tools run against older source snapshots, so their sibling
# imports deliberately do not depend on the selected IsoExec package layout.
sys.path.insert(0, str(Path(__file__).parent))
try:
    from performance_common import (
        digest,
        external,
        positive,
        validate_import_origins,
        validate_inputs,
        validate_manifest,
    )
    from prepare_performance_inputs import pack
    from run_training_performance import (
        check_prepared_identity,
        gpu_preflight,
        trainer_environment,
    )
    from summarize_performance import compare_runs
finally:
    sys.path.pop(0)


class ToolsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='performance-cpu-', dir='/mnt/local_store')
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def save(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return path

    def inputs(self):
        rows = [{'prompt_token_ids': [i + 1, i + 2], 'output_token_ids': [i + 3, i + 4]}
                for i in range(8)]
        return {'schema': 1, 'loss': 'teacher-forced-nll', 'token_totals': [6, 7], 'vocab_size': 32,
                'replicas': {str(dp): pack(rows, [6, 7], dp) for dp in range(2)}}

    def test_packing_masks_and_distinct_dp(self):
        data = self.inputs()
        validate_inputs(self.save('input.json', data))
        self.assertEqual(data['replicas']['0'][0]['lengths'], [4, 2])
        self.assertEqual(data['replicas']['0'][0]['masked_positions'], [3, 5])
        self.assertEqual(data['replicas']['0'][0]['valid_tokens'], 4)
        self.assertNotEqual(data['replicas']['0'][0]['token_ids'], data['replicas']['1'][0]['token_ids'])
        self.assertEqual(data['replicas']['0'][1]['selected_requests'][0]['line'], 2)

    def test_reject_bad_masks_tokens_and_insufficient_input(self):
        for field, value in [('masked_positions', [0]), ('token_ids', [True] * 6), ('valid_tokens', 0)]:
            data = self.inputs()
            data['replicas']['0'][0][field] = value
            with self.assertRaises(ValueError):
                validate_inputs(self.save('bad-input.json', data))
        with self.assertRaises(ValueError):
            pack([], [20480], 0)

    def test_positive_and_external_guards(self):
        for n in ('0', '-1'):
            with self.assertRaises(ValueError):
                positive(n)
        with self.assertRaises(ValueError):
            external('/home/ray/default/output')

    def test_source_and_skyrl_receipt_guards(self):
        source = self.root / 'source'
        source.mkdir()
        (source / 'one.py').write_text('pass\n')
        repo = {'path': str(source), 'head': 'fixture', 'files': {'one.py': digest(source / 'one.py')}}
        receipt = self.save('receipt.json', {'isoexec': repo, 'skyrl': repo})
        reference = {'path': str(receipt), 'sha256': digest(receipt)}
        manifest = {'schema': 1, 'variant': 'current-off', 'updates': False,
                    'receipt': reference, 'skyrl_receipt': reference, 'isoexec': repo, 'skyrl': repo}
        path = self.save('manifest.json', manifest)
        validate_manifest(path)
        bad = copy.deepcopy(manifest)
        bad['skyrl']['head'] = 'unrecorded'
        with self.assertRaises(ValueError):
            validate_manifest(self.save('bad.json', bad))
        (source / 'one.py').write_text('changed\n')
        with self.assertRaises(ValueError):
            validate_manifest(path)

    def test_actual_import_origin_guard(self):
        repo = self.root / 'source'
        iso = repo / 'isoexec/__init__.py'
        opt = repo / 'skyrl/backends/skyrl_train/distributed/megatron/optimizer.py'
        for path in (iso, opt):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('pass\n')
        receipt = {'path': str(repo), 'files': {str(p.relative_to(repo)): digest(p) for p in (iso, opt)}}
        manifest = {'isoexec': receipt, 'skyrl': receipt}
        modules = {'isoexec': SimpleNamespace(__file__=str(iso)),
                   'skyrl.backends.skyrl_train.distributed.megatron.optimizer': SimpleNamespace(__file__=str(opt))}
        validate_import_origins(manifest, modules)
        modules['isoexec'] = SimpleNamespace(__file__=__file__)
        with self.assertRaises(ValueError):
            validate_import_origins(manifest, modules)

    def test_static_environment_and_no_runtime_imports(self):
        root = self.root / 'source'
        path = root / 'isoexec/runtimes/eager/host.py'
        path.parent.mkdir(parents=True)
        path.write_text('raise RuntimeError("must not import")\nTRAINER_ENV: dict[str,str] = {"ISOEXEC": "1"}\n')
        # Pytest may import this test through the isoexec package. Check the
        # standalone tool in a fresh interpreter so this guard still proves
        # that environment extraction never imports the selected runtime.
        subprocess.run(
            [sys.executable, '-c',
             'import sys; from pathlib import Path; '
             'from run_training_performance import trainer_environment; '
             'assert trainer_environment(Path(sys.argv[1])) == {"ISOEXEC": "1"}; '
             'assert "torch" not in sys.modules; assert "isoexec" not in sys.modules',
             str(root)],
            cwd=Path(__file__).parent, check=True, capture_output=True, text=True,
        )

    def test_prepared_identity(self):
        note = {'variant': 'current-off', 'command': ['command'], 'manifest_sha256': 'a',
                'input_sha256': 'b', 'config_sha256': 'c', 'tool_hashes': {'probe.py': 'd'}}
        self.save('prepared.json', note)
        check_prepared_identity(self.root, note)
        changed = dict(note, input_sha256='different')
        with self.assertRaises(ValueError):
            check_prepared_identity(self.root, changed)

    def test_gpu_guard_with_mock_queries_only(self):
        free = SimpleNamespace(returncode=0, stdout='', stderr='')
        devices = SimpleNamespace(returncode=0, stdout='\n'.join(f'{i}, GPU-{i}' for i in range(8)), stderr='')
        busy = SimpleNamespace(returncode=0, stdout='GPU-0, 123, worker\n', stderr='')
        with patch('run_training_performance.subprocess.run', side_effect=[devices, free]):
            gpu_preflight(self.root)
        with patch('run_training_performance.subprocess.run', side_effect=[devices, busy]), self.assertRaises(RuntimeError):
            gpu_preflight(self.root)
        with patch('run_training_performance.subprocess.run', side_effect=OSError('missing tool')), self.assertRaises(RuntimeError):
            gpu_preflight(self.root)

    def fixture_run(self, variant, seconds):
        out = self.root / variant
        self.save(f'{variant}/exit.json', {'returncode': 0})
        for rank in range(8):
            setup = {'variant': variant, 'rank': rank, 'dp_rank': rank // 4, 'tp_rank': rank % 4,
                     'input_sha256': 'input', 'config_sha256': 'config', 'manifest_sha256': variant,
                     'seed': 42, 'placement': {'tp': 4, 'dp': 2, 'ep': 8, 'etp': 1},
                     'microbatches_per_update': 2, 'token_totals': [6, 7], 'valid_tokens': [4, 5],
                     'loss': 'teacher-forced-nll', 'diagnostics': variant == 'current-on',
                     'warmup_updates': 1, 'measured_updates': 2, 'torch_threads': 24,
                     'capture_hooks_installed': False, 'source_receipt_head': variant,
                     'harness_sha256': 'harness', 'runtime_files_sha256': 'old' if variant == 'old-recorded' else 'current',
                     'workspace_bytes': [131072, 1024]}
            rows = [{'rank': rank, 'update': u, 'warmup': False, 'seconds': seconds,
                     'loss': 1., 'grad_norm': 2., 'success': True} for u in (2, 3)]
            self.save(f'{variant}/rank{rank}/summary.json', {'status': 'completed', 'setup': setup, 'measured': rows})
        return out

    def test_matched_report_and_rejections(self):
        runs = [self.fixture_run(v, t) for v, t in [('old-recorded', 10.), ('current-off', 11.), ('current-on', 12.)]]
        result = compare_runs(runs, 0.)
        self.assertFalse(result['current_off_nll_threshold_met'])
        self.assertFalse(result['production_parity_verified'])
        self.assertEqual(result['diagnostic_incremental_median_seconds'], 1.)
        path = runs[1] / 'rank7/summary.json'
        row = json.loads(path.read_text())
        row['measured'].pop()
        path.write_text(json.dumps(row))
        with self.assertRaises(ValueError):
            compare_runs(runs, 0.)

    def test_cli_help_imports_no_runtime(self):
        here = Path(__file__).parent
        for name in ('prepare_performance_inputs.py', 'training_performance_probe.py',
                     'run_training_performance.py', 'summarize_performance.py'):
            code = ('import runpy,sys; sys.argv=[sys.argv[1],"--help"]; '
                    '\ntry: runpy.run_path(sys.argv[0],run_name="__main__")'
                    '\nexcept SystemExit as e: assert e.code == 0'
                    '\nassert "torch" not in sys.modules and "isoexec" not in sys.modules')
            subprocess.run([sys.executable, '-B', '-c', code, str(here / name)],
                           cwd=here, stdout=subprocess.DEVNULL, check=True)


if __name__ == '__main__':
    unittest.main()
