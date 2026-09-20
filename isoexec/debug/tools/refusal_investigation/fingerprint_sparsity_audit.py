#!/usr/bin/env python3
"""Audit saved additive fingerprints using only Python integers and synthetic CPU bytes."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

MOD = 1 << 64
K1, K2, C = 0x2545F4914F6CDD1D, 0x5851F42D4C957F2D, 0x1D8E4E27C47D124
N = 65536


def signed(value):
    return value if value < MOD // 2 else value - MOD


def fingerprint(data):
    a = sum(value * (2 * index + 1) for index, value in enumerate(data))
    b = sum(value ^ (((index + 1) * C) % MOD) for index, value in enumerate(data))
    return (a * K1) % MOD, (b * K2) % MOD


def unmix(before, after):
    return tuple(signed(((b - a) * pow(k, -1, MOD)) % MOD) for a, b, k in zip(before, after, (K1, K2)))


def lanes(encoded):
    assert len(encoded) == 32
    return int(encoded[:16], 16), int(encoded[16:], 16)


def single_byte_candidates(da, db):
    result = []
    for delta in range(-255, 256):
        if not delta or da % delta:
            continue
        weight = da // delta
        if not 1 <= weight <= 2 * N - 1 or weight % 2 != 1:
            continue
        index = (weight - 1) // 2
        mask = ((index + 1) * C) & 255
        old = [
            value
            for value in range(256)
            if 0 <= value + delta <= 255 and ((value + delta) ^ mask) - (value ^ mask) == db
        ]
        if old:
            result.append(
                {
                    "byte_index": index,
                    "byte_delta": delta,
                    "old_bytes": old,
                    "fp32_index_in_chunk": index // 4,
                    "byte_offset_in_fp32": index % 4,
                }
            )
    return result


def controls():
    # The mask's low byte repeats every 64 byte positions. Exhaust all byte pairs.
    checked, satisfying = 0, [0] * 4
    for index in range(64):
        mask = ((index + 1) * C) & 255
        for old in range(256):
            for new in range(256):
                delta = new - old
                da, db = (2 * index + 1) * delta, (new ^ mask) - (old ^ mask)
                assert (db - delta) % 8 == 0
                assert (da - db - 2 * index * delta) % 8 == 0
                checked += 1
                satisfying[index % 4] += (da - db) % 8 == 0

    def array_control(index, old, new):
        before = bytearray(N)
        before[index] = old
        after = before.copy()
        after[index] = new
        delta = unmix(fingerprint(before), fingerprint(after))
        return {
            "byte_index": index,
            "old": old,
            "new": new,
            "delta": delta,
            "mod8_equal": (delta[0] - delta[1]) % 8 == 0,
        }

    negative = array_control(1, 0, 1)
    assert negative["delta"] == (3, 1) and not negative["mod8_equal"]
    non_lsb = [array_control(1, 0, 4), array_control(2, 0, 2)]
    assert all(row["mod8_equal"] for row in non_lsb)
    before = bytearray([2]) * N
    after = before.copy()
    for index in range(0, N - 2, 3):
        after[index : index + 3] = bytes((3, 0, 3))
    assert fingerprint(before) == fingerprint(after)
    changed_bytes = sum(a != b for a, b in zip(before, after))
    changed_words = sum(before[i : i + 4] != after[i : i + 4] for i in range(0, N, 4))
    assert changed_bytes == N - 1 and changed_words == N // 4
    assert all(math.isfinite(v) for data in (before, after) for v in struct.unpack(f"<{N // 4}f", data))
    return {
        "exhaustive_pairs": checked,
        "mod8_equal_counts_by_offset_mod4": satisfying,
        "universal_identity_counterexample": negative,
        "non_lsb_positive_controls": non_lsb,
        "exact_dense_collision": {
            "changed_bytes": changed_bytes,
            "changed_fp32_words": changed_words,
            "all_float32_values_finite": True,
            "fingerprint": [f"{x:016x}" for x in fingerprint(before)],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoded", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(Path("/mnt/local_store").resolve()):
        raise ValueError("result must remain under /mnt/local_store")
    decoded = json.loads(args.decoded.read_text())
    rows = []
    for row in decoded["localization"]["different_chunk_details"]:
        da, db = unmix(lanes(row["majority_hash"]), lanes(row["rank2_6_hash"]))
        assert abs(da) <= 255 * N * N < MOD // 2
        assert abs(db) <= 255 * N < MOD // 2
        candidates = single_byte_candidates(da, db)
        # Validate a witness for every candidate against full 64-KiB fingerprint arrays.
        for candidate in candidates:
            before = bytearray(N)
            index, delta = candidate["byte_index"], candidate["byte_delta"]
            before[index] = candidate["old_bytes"][0]
            after = before.copy()
            after[index] += delta
            assert unmix(fingerprint(before), fingerprint(after)) == (da, db)
        rows.append(
            {
                "chunk": row["chunk"],
                "weighted_byte_delta": da,
                "xor_byte_delta": db,
                "mod8_equal": (da - db) % 8 == 0,
                "single_byte_candidates": candidates,
                "minimum_changed_bytes": 1 if candidates else 2,
            }
        )
    root = Path(__file__).resolve().parents[4]
    source_hashes = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (root / "isoexec/debug/refusal/weights.py", root / "isoexec/debug/refusal/weight_hash_kernel.py")
    }
    result = {
        "scope": "Exact additive-lane constraints, not unique recovery of original bytes or numerical error.",
        "direction": "ranks 2/6 minus ranks 0/1/3/4/5/7; neither is asserted correct",
        "source_sha256": source_hashes,
        "decoded_sha256": hashlib.sha256(args.decoded.read_bytes()).hexdigest(),
        "unmixed_absolute_bounds": {"weighted": 255 * N * N, "xor": 255 * N},
        "controls": controls(),
        "chunks": rows,
        "minimum_changed_bytes_total": sum(r["minimum_changed_bytes"] for r in rows),
        "minimum_changed_fp32_elements_total": len(rows),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "changed_chunks": len(rows),
                "single_byte_compatible_chunks": sum(bool(r["single_byte_candidates"]) for r in rows),
                "minimum_changed_bytes": result["minimum_changed_bytes_total"],
                "output": str(args.out),
            }
        )
    )


if __name__ == "__main__":
    main()
