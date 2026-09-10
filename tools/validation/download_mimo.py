"""Download a pinned MiMo checkpoint outside the source workspace.

Usage: python tools/validation/download_mimo.py --output /mnt/local_store/isoexec-bringup/models/MiMo-7B-RL
Requires huggingface_hub in the bringup environment. No remote code is executed.
"""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

p = argparse.ArgumentParser()
p.add_argument('--output', type=Path, required=True)
p.add_argument('--revision', default='6299b5a2c45daf0c429285c92b8e61a5bd011c0d')
a = p.parse_args()
if not str(a.output.resolve()).startswith('/mnt/local_store/'):
    p.error('output must resolve under /mnt/local_store (/mnt/local_store)')
snapshot_download('XiaomiMiMo/MiMo-7B-RL', revision=a.revision, local_dir=a.output,
                  allow_patterns=['*.json', '*.safetensors', '*.py', 'merges.txt'])
