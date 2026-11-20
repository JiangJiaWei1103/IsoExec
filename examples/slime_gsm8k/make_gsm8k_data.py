"""Build the GSM8K files both arms read, in the prompt format of verl's stock preprocessing.

Usage: make_gsm8k_data.py SOURCE_DIR TARGET_DIR
  SOURCE_DIR holds train.parquet and test.parquet of the HF dataset zhuzilin/gsm8k at revision
  0cbd9f31d91ac21a7613dcbc7fef992adac459ae (their question/answer columns are the raw GSM8K fields).
  TARGET_DIR must not exist; it gets train.parquet and test.parquet with the columns messages and label, for
  slime's `--input-key messages --label-key label`.

Source of the format: volcengine/verl@6e7db963 examples/data_preprocess/gsm8k.py (prompt = one user message,
question + " " + instruction; label = the text after "#### " with commas removed).
"""
import hashlib
import os
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq

INSTRUCTION = 'Let\'s think step by step and output the final answer after "####".'


def ground_truth(answer: str) -> str:
    match = re.search("#### (\\-?[0-9\\.\\,]+)", answer)
    assert match is not None
    return match.group(0).split("#### ")[1].replace(",", "")


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=False)
    for split in ("train", "test"):
        table = pq.read_table(f"{src}/{split}.parquet")
        questions = table.column("question").to_pylist()
        answers = table.column("answer").to_pylist()
        source_labels = table.column("label").to_pylist()
        messages = [[{"role": "user", "content": q + " " + INSTRUCTION}] for q in questions]
        labels = [ground_truth(a) for a in answers]
        differing = sum(1 for x, y in zip(labels, source_labels, strict=True) if x != y)
        print(f"{split}: rows={len(questions)} labels differing from the zhuzilin label column: {differing}")
        out = pa.table({"messages": messages, "label": labels})
        path = f"{dst}/{split}.parquet"
        pq.write_table(out, path)
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        print(f"  wrote {path} sha256={digest} columns={out.column_names} pyarrow={pa.__version__}")


if __name__ == "__main__":
    main()
