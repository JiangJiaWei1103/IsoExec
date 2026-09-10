#!/usr/bin/env python3
"""Download bringup checkpoints and prepare verl's native GSM8K format."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

MODELS = {
    "qwen": "Qwen/Qwen3.5-9B",
    "mimo": "XiaomiMiMo/MiMo-7B-RL",
    "glm": "zai-org/GLM-4.7-Flash",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/mnt/local_store/isoexec-bringup"))
    parser.add_argument("--models", nargs="*", choices=MODELS, default=["qwen", "mimo", "glm"])
    parser.add_argument("--skip-dataset", action="store_true")
    args = parser.parse_args()
    storage = Path("/mnt/local_store")
    if not storage.is_dir():
        parser.error("resolve /mnt/local_store to mounted storage before downloading")
    root = args.root.resolve()
    if not root.is_relative_to(storage.resolve()):
        parser.error("--root must be under /mnt/local_store")
    root.mkdir(parents=True, exist_ok=True)
    # Set these before importing clients so no caches spill into the source tree.
    os.environ["HF_HOME"] = str(root / "hf")
    os.environ["HF_DATASETS_CACHE"] = str(root / "hf" / "datasets")
    os.environ["TMPDIR"] = str(root / "tmp")
    (root / "tmp").mkdir(exist_ok=True)
    from huggingface_hub import HfApi, snapshot_download

    receipt_path = root / "data-receipt.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    receipt.setdefault("models", {})
    for name in args.models:
        repo = MODELS[name]
        revision = HfApi().model_info(repo).sha
        path = snapshot_download(
            repo,
            revision=revision,
            local_dir=root / "models" / repo.split("/")[-1],
            ignore_patterns=["*.msgpack", "*.h5", "*.bin"],
        )
        receipt["models"][name] = {"repo": repo, "revision": revision, "path": path}
    if not args.skip_dataset:
        from datasets import load_dataset

        dataset = load_dataset("openai/gsm8k", "main")
        destination = root / "datasets" / "gsm8k"
        destination.mkdir(parents=True, exist_ok=True)
        receipt["dataset"] = {}
        for split, rows in dataset.items():

            def convert(example, index, split=split):
                question, answer = example["question"], example["answer"]
                match = re.search(r"#### (\-?[0-9\.\,]+)", answer)
                if match is None:
                    raise ValueError(f"GSM8K {split} row {index} has no answer marker")
                return {
                    "data_source": "openai/gsm8k",
                    "prompt": [
                        {
                            "role": "user",
                            "content": question
                            + ' Let\'s think step by step and output the final answer after "####".',
                        }
                    ],
                    "ability": "math",
                    "reward_model": {"style": "rule", "ground_truth": match.group(1).replace(",", "")},
                    "extra_info": {"split": split, "index": index, "answer": answer, "question": question},
                }

            rows.map(convert, with_indices=True, remove_columns=rows.column_names).to_parquet(
                str(destination / f"{split}.parquet")
            )
            receipt["dataset"][split] = {"rows": len(rows), "fingerprint": rows._fingerprint}
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
