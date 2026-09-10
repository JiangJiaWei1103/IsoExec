"""Download the pinned GLM-4.7-Flash checkpoint outside the source workspace."""
import argparse
import json
from pathlib import Path
import os

REPO = "zai-org/GLM-4.7-Flash"
REVISION = "7dd20894a642a0aa287e9827cb1a1f7f91386b67"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/mnt/local_store")
    args = parser.parse_args()
    root = Path(args.root)
    if not root.is_dir():
        raise SystemExit(f"resolve the requested storage path first: {root}")
    if root.resolve().is_relative_to(Path('/home/ray/default').resolve()):
        raise SystemExit("model and cache storage must be outside the source workspace")
    os.environ['HF_HOME'] = str(root / 'isoexec-bringup/glm/hf')
    from huggingface_hub import snapshot_download
    destination = root / 'models/GLM-4.7-Flash'
    snapshot_download(REPO, revision=REVISION, local_dir=str(destination), max_workers=8)
    from safetensors import safe_open
    index = json.loads((destination / 'model.safetensors.index.json').read_text())['weight_map']
    count = 0
    for shard in sorted(set(index.values())):
        with safe_open(destination / shard, framework='pt', device='cpu') as handle:
            actual = set(handle.keys())
            expected = {key for key, filename in index.items() if filename == shard}
            if actual != expected:
                raise RuntimeError(f"index coverage mismatch for {shard}")
            count += len(actual)
    receipt = {'repo': REPO, 'revision': REVISION, 'path': str(destination), 'tensors': count,
               'shards': len(set(index.values())), 'bytes': sum(p.stat().st_size for p in destination.glob('*.safetensors'))}
    (destination / 'isoexec-download.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
