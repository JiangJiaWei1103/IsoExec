"""Two-GPU Ray proof of symmetric-memory rendezvous under CUDA visibility modes."""
import argparse
import json
import os
from pathlib import Path
import sys

import ray


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('masked', 'unmasked'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(Path('/mnt/local_store').resolve()):
        parser.error('output must be under /mnt/local_store')
    inherited = {k: v for k, v in os.environ.items() if k in
        {'LD_LIBRARY_PATH', 'CUDA_HOME', 'CUDA_LIB_PATH', 'TMPDIR', 'XDG_CACHE_HOME'}}
    ray.init(address='auto', runtime_env={'py_executable': sys.executable, 'env_vars': inherited})
    modes = {}
    if args.mode == 'unmasked':
        modes = {'RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES': '1',
                 'CUDA_VISIBLE_DEVICES': ','.join(map(str, range(int(ray.cluster_resources()['GPU']))))}

    @ray.remote(num_gpus=1)
    class Rank:
        def address(self):
            import socket
            with socket.socket() as sock:
                sock.bind(('', 0))
                return ray.util.get_node_ip_address(), sock.getsockname()[1]

        def run(self, rank, address):
            from datetime import timedelta
            import torch
            import torch.distributed as dist
            from torch.distributed import _symmetric_memory as symm
            physical = int(ray.get_gpu_ids()[0])
            local = physical if args.mode == 'unmasked' else 0
            torch.cuda.set_device(local)
            result = {'rank': rank, 'physical_gpu': physical, 'local_device': local,
                      'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
            try:
                dist.init_process_group('nccl', init_method=f'tcp://{address[0]}:{address[1]}',
                    world_size=2, rank=rank, timeout=timedelta(seconds=60), device_id=torch.device('cuda', local))
                buffer = symm.empty(1024, dtype=torch.float32, device=torch.device('cuda', local))
                handle = symm.rendezvous(buffer, dist.group.WORLD)
                result['rendezvous_ok'] = handle is not None
            except Exception as exc:
                result.update(rendezvous_ok=False, error=f'{type(exc).__name__}: {exc}')
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()
            return result

    actors = [Rank.options(runtime_env={'env_vars': {**inherited, **modes}, 'py_executable': sys.executable}).remote() for _ in range(2)]
    try:
        address = ray.get(actors[0].address.remote())
        result = {'mode': args.mode, 'ranks': ray.get([a.run.remote(i, address) for i, a in enumerate(actors)])}
        args.out.write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    finally:
        for actor in actors:
            ray.kill(actor)
        ray.shutdown()


if __name__ == '__main__':
    main()
