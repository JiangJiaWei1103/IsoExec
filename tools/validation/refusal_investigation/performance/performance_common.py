"""Standard-library validation shared by the staged timing tools."""

import hashlib
import json
from pathlib import Path

EXTERNAL = Path('/mnt/local_store').resolve()
VARIANTS = ('old-recorded', 'current-off', 'current-on')


def positive(value):
    value = int(value)
    if value < 1:
        raise ValueError('Expected a positive integer')
    return value


def external(path):
    path = Path(path).resolve()
    if not path.is_relative_to(EXTERNAL):
        raise ValueError(f'Generated state must be outside the workspace: {path}')
    return path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = external(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def check_files(root, files):
    root = Path(root).resolve()
    if not files:
        raise ValueError('Empty source manifest')
    for relative, expected in files.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or digest(path) != expected:
            raise ValueError(f'Source receipt mismatch: {relative}')


def validate_manifest(path):
    value = read_json(path)
    if value.get('schema') != 1 or value.get('variant') not in VARIANTS:
        raise ValueError('Unknown variant manifest')
    old = value['variant'] == 'old-recorded'
    if old and len(value['isoexec']['files']) != 721:
        raise ValueError('The recorded avoueh source must contain exactly 721 receipt files')
    if value['updates'] != (value['variant'] == 'current-on'):
        raise ValueError('Diagnostic setting disagrees with variant')
    receipt_path = Path(value['receipt']['path'])
    if digest(receipt_path) != value['receipt']['sha256']:
        raise ValueError('Original source receipt changed')
    receipt = read_json(receipt_path)
    if value['isoexec'] != receipt['isoexec']:
        raise ValueError('Variant source differs from its recorded receipt')
    skyrl_receipt = value['skyrl_receipt']
    if digest(skyrl_receipt['path']) != skyrl_receipt['sha256']:
        raise ValueError('SkyRL recorded receipt changed')
    recorded_skyrl = read_json(skyrl_receipt['path'])['skyrl']
    if value['skyrl'] != recorded_skyrl:
        raise ValueError('SkyRL source differs from its explicit recorded receipt')
    if old:
        old_files, current_files = receipt['skyrl']['files'], recorded_skyrl['files']
        changes = {p for p in old_files.keys() | current_files.keys()
                   if old_files.get(p) != current_files.get(p)}
        allowed = {'skyrl/backends/skyrl_train/workers/megatron/megatron_worker.py'}
        if changes != allowed:
            raise ValueError('SkyRL compatibility extends beyond the unused worker diagnostic callsites')
    check_files(value['isoexec']['path'], value['isoexec']['files'])
    check_files(value['skyrl']['path'], value['skyrl']['files'])
    return value


def validate_inputs(path):
    value = read_json(path)
    if value.get('schema') != 1 or value.get('loss') != 'teacher-forced-nll':
        raise ValueError('Unsupported input bundle')
    totals = value['token_totals']
    if not totals or any(type(n) is not int or n < 2 for n in totals):
        raise ValueError('Invalid packed token totals')
    if set(value['replicas']) != {'0', '1'}:
        raise ValueError('Inputs must include both DP replicas')
    vocab = value['vocab_size']
    for dp, batches in value['replicas'].items():
        if len(batches) != len(totals):
            raise ValueError(f'DP{dp} has wrong microbatch count')
        for total, batch in zip(totals, batches, strict=True):
            ids, lengths = batch['token_ids'], batch['lengths']
            if len(ids) != total or any(type(i) is not int or not 0 <= i < vocab for i in ids):
                raise ValueError('Invalid token IDs')
            if not lengths or any(type(n) is not int or n < 1 for n in lengths) or sum(lengths) != total:
                raise ValueError('Invalid packed sequence lengths')
            cu = [0]
            for length in lengths:
                cu.append(cu[-1] + length)
            if batch['cu_seqlens'] != cu or batch['masked_positions'] != [n - 1 for n in cu[1:]]:
                raise ValueError('Packing/mask boundaries disagree')
            if batch['valid_tokens'] != total - len(lengths) or batch['valid_tokens'] < 1:
                raise ValueError('Empty or incorrect valid-token count')
            if batch['padding_tokens'] != 0 or batch['max_seqlen'] != max(lengths):
                raise ValueError('Padding/max sequence metadata disagree')
    return value


def validate_config(path, inputs):
    if digest(path) != inputs['config_sha256']:
        raise ValueError('Production config differs from the fixed input bundle')
    config = read_json(path)
    model_path = Path(config['trainer']['policy']['model']['path']).resolve()
    if str(model_path) != inputs['checkpoint']['path']:
        raise ValueError('Checkpoint path differs')
    for name, expected in inputs['checkpoint']['metadata_hashes'].items():
        if digest(model_path / name) != expected:
            raise ValueError(f'Checkpoint metadata changed: {name}')
    for item in inputs['checkpoint']['weight_files']:
        stat = (model_path / item['name']).stat()
        if stat.st_size != item['size'] or stat.st_mtime_ns != item['mtime_ns']:
            raise ValueError(f'Checkpoint file identity changed: {item["name"]}')
    policy = config['trainer']['policy']
    expected = {'tensor_model_parallel_size': 4, 'pipeline_model_parallel_size': 1,
                'context_parallel_size': 1, 'expert_model_parallel_size': 8,
                'expert_tensor_parallel_size': 1}
    if any(policy['megatron_config'][key] != value for key, value in expected.items()):
        raise ValueError('Production topology differs from TP4/DP2/EP8/ETP1')
    options = policy['megatron_config']['optimizer_config_kwargs']
    if not all(options.get(key) for key in ('overlap_cpu_optimizer_d2h_h2d',
                                           'use_precision_aware_optimizer', 'optimizer_cpu_offload')):
        raise ValueError('Expected precision-aware overlapping CPU offload optimizer')
    if options.get('optimizer_offload_fraction') != 1:
        raise ValueError('Expected complete CPU optimizer offload')
    if not config['trainer']['gradient_checkpointing']:
        raise ValueError('Expected production gradient checkpointing')
    if policy['megatron_config']['transformer_config_kwargs']['recompute_num_layers'] != 1:
        raise ValueError('Expected recompute span 1')
    return config


def validate_import_origins(manifest, modules):
    """Check every loaded Python module from either guarded repository."""
    origins = {}
    for name, module in list(modules.items()):
        owner = next((repo for repo in ('isoexec', 'skyrl')
                      if name == repo or name.startswith(repo + '.')), None)
        if owner is None:
            continue
        filename = getattr(module, '__file__', None)
        if filename is None:
            continue
        path = Path(filename).resolve()
        root = Path(manifest[owner]['path']).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f'Imported {name} from a different source tree: {path}')
        relative = str(path.relative_to(root))
        if manifest[owner]['files'].get(relative) != digest(path):
            raise ValueError(f'Imported module is not in the source receipt: {name}')
        origins[name] = relative
    if 'isoexec' not in origins or 'skyrl.backends.skyrl_train.distributed.megatron.optimizer' not in origins:
        raise ValueError('Expected imported runtime source modules are missing')
    return origins
