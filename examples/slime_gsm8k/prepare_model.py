"""Download Qwen/Qwen3.8-27B at a pinned revision and write the view without MTP that both arms load.

Usage: prepare_model.py REPO REVISION SOURCE_DIR TARGET_DIR
  e.g. prepare_model.py Qwen/Qwen3.8-27B 37561816e66b5b9153b1b64c10968c18c1e6f4a0 $WORK/models/Qwen3.8-27B $MODEL_VIEW

TARGET_DIR gets: config.json with text_config.mtp_num_hidden_layers = 0; every safetensors shard without the
tensors named mtp.* (a shard that has none is hardlinked, so SOURCE_DIR and TARGET_DIR must be on one
filesystem); model.safetensors.index.json without the mtp.* keys; symlinks to every other file of SOURCE_DIR
(tokenizer, chat_template.jinja). This is the code that built the view both arms read in the reference runs.
Needs huggingface_hub and safetensors (both environments have them) and network access to huggingface.co.
"""
import json
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

repo, revision, source, target = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
snapshot_download(repo, revision=revision, local_dir=source)
config = json.loads((source / "config.json").read_text())
text = config.get("text_config", config)
text["mtp_num_hidden_layers"] = 0
target.mkdir(parents=True, exist_ok=True)
index = json.loads((source / "model.safetensors.index.json").read_text())
for shard in sorted(set(index["weight_map"].values())):
    if (target / shard).is_file():
        continue
    with safe_open(source / shard, framework="pt", device="cpu") as handle:
        names = list(handle.keys())
        has_mtp = any(name.startswith("mtp.") for name in names)
        if has_mtp:
            tensors = {name: handle.get_tensor(name) for name in names if not name.startswith("mtp.")}
            meta = handle.metadata()
    building = target / f".{shard}.building"
    if building.exists():
        building.unlink()
    if has_mtp:
        save_file(tensors, building, metadata=meta)
    else:
        # A shard without MTP tensors is the same bytes: hardlink it (never modified in place).
        os.link(source / shard, building)
    os.replace(building, target / shard)
for item in source.iterdir():
    if item.name not in {"config.json", "model.safetensors.index.json", ".cache"} and not item.name.endswith(".safetensors"):
        link = target / item.name
        if not link.exists():
            link.symlink_to(item, target_is_directory=item.is_dir())
(target / "config.json").write_text(json.dumps(config))
index["weight_map"] = {k: v for k, v in index["weight_map"].items() if not k.startswith("mtp.")}
(target / "model.safetensors.index.json").write_text(json.dumps(index))
print("MODEL_READY=" + str(target))
