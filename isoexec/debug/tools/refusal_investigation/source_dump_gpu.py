"""Two-rank GPU negative control for source-replica fragment capture."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import isoexec
from isoexec.checks import Refusal
from isoexec.debug.refusal.provenance import IntersectionPlan, ReshardProof
from isoexec.debug.refusal.weights import hash_tensors
from isoexec.runtimes.parallel import LocalSpec
from types import SimpleNamespace

parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
if not args.out.resolve().is_relative_to(Path('/mnt/local_store').resolve()):
    raise ValueError('Output must be below /mnt/local_store')
source_root = Path(__file__).resolve().parents[4]
assert Path(isoexec.__file__).resolve().is_relative_to(source_root)
assert int(os.environ['WORLD_SIZE']) == 2
rank = int(os.environ['RANK'])
local_rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local_rank)
dist.init_process_group('gloo')
try:
    path = args.out / f'rank{rank}'
    path.mkdir(parents=True, exist_ok=False)
    name = 'router.weight'
    spec = LocalSpec(name, (256, 2048), None, None, (), 'float32', 1)
    plan = IntersectionPlan([{name: spec}] * 2, [{name: spec}] * 2)
    original = torch.arange(256 * 2048, dtype=torch.float32).reshape(256, 2048) / 8192 + 0.03125
    if rank == 1:
        original.view(torch.int32)[111, 733] ^= 1
    tensor = original.to(device=f'cuda:{local_rank}')
    # CPU and GPU hashes must agree, independently of the expected mismatch.
    assert hash_tensors([(name, tensor)]) == hash_tensors([(name, original)])
    stage = SimpleNamespace(_isoexec_trainer_sync={'artifact_dir': str(path)})
    proof = ReshardProof(stage, plan, rank)
    refusal = None
    try:
        proof.prepare(iter([(name, tensor)]))
    except Refusal as error:
        refusal = str(error)
    assert refusal and 'reshard-provenance' in refusal
    report = json.loads((path / 'provenance.json').read_text())
    assert report['verdict'] == 'reshard-provenance-mismatch'
    conflict, = report['source_conflicts']
    assert set(conflict['replica_fingerprints']) == {'0', '1'}
    assert len(set(conflict['replica_fingerprints'].values())) == 2
    dump, = report['source_dumps']
    assert dump['rank'] == rank and dump['dump_matches_capture']
    assert 'dump_error' not in dump
    saved = torch.load(dump['tensor_file'], map_location='cpu', weights_only=True)
    assert saved['tensor'].device.type == 'cpu'
    assert torch.equal(saved['tensor'].view(torch.int32), original.view(torch.int32))
    assert saved['proof']['hashes'] == hash_tensors([(0, saved['tensor'])])[0]
    tensor_hash = hashlib.sha256(saved['tensor'].numpy().tobytes()).hexdigest()
    result = {
        'rank': rank, 'local_rank': local_rank, 'device': torch.cuda.get_device_name(local_rank),
        'refused': True, 'cpu_gpu_hash_parity': True, 'dump_bitwise_matches_original': True,
        'dump_matches_capture': dump['dump_matches_capture'], 'tensor_sha256': tensor_hash,
        'tensor_file': dump['tensor_file'], 'shape': [256, 2048], 'dtype': 'float32',
        'planted_bitflip': {'index': [111, 733], 'int32_xor': 1} if rank == 1 else None,
        'isoexec_path': isoexec.__file__,
        'source_sha256': hashlib.sha256((source_root / 'isoexec/debug/refusal/provenance.py').read_bytes()).hexdigest(),
    }
    (path / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
    dist.barrier()
    if rank == 0:
        both = [json.loads((args.out / f'rank{r}/validation.json').read_text()) for r in range(2)]
        assert both[0]['tensor_sha256'] != both[1]['tensor_sha256']
        args.out.joinpath('summary.json').write_text(json.dumps({'passed': True, 'ranks': both}, indent=2) + '\n')
        print('PASS: both GPU replicas refused and saved exact CPU fragments; CPU/GPU hashes match', flush=True)
finally:
    dist.destroy_process_group()
