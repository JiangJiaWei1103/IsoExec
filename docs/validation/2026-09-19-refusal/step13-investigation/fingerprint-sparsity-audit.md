# Saved fingerprint difference audit

The saved step-13 router fingerprints prove replica inequality, assuming the recorded hashes were computed correctly. Their algebra also gives a conservative lower bound of **44 changed bytes across at least 30 FP32 elements** between ranks 2/6 and ranks 0/1/3/4/5/7. It does **not** establish that the difference is sparse, confined to low mantissa bytes, a particular number of ULPs, or caused by a particular operation. Neither replica group is established as correct.

All nine proposed single low-byte ±1 explanations satisfy both lane differences for some old byte values. Those explanations remain conditional: the original bytes were not dumped, and the constraints do not uniquely recover them. A CPU control changes 65,535 of 65,536 bytes, including every FP32 word, while preserving both hash lanes exactly.

This audit used only Python integer arithmetic and synthetic CPU byte arrays. It did not import model/runtime modules, use GPUs, modify runtime sources, or interfere with production. The reproduction tool is [fingerprint_sparsity_audit.py](../../../../isoexec/debug/tools/refusal_investigation/fingerprint_sparsity_audit.py).

## Evidence and exact arithmetic

Input: `/mnt/local_store/refusal-work-20260919/step13-provenance-decoded.json`.

Independent results, source SHA-256 values, exhaustive candidate old-byte sets, and CPU controls: `/mnt/local_store/refusal-work-20260919/step13-investigation/fingerprint-sparsity-audit.json`. All 30 recomputed signed differences agree with the earlier `fingerprint-difference-bounds.json` in that directory.

The [CPU implementation](../../../../isoexec/debug/refusal/weights.py:49) and [GPU implementation](../../../../isoexec/debug/refusal/weight_hash_kernel.py:16) use the following formula, independently for each 65,536-byte chunk. Positions `i` restart at zero in each chunk:

```text
M  = 2^64
K1 = 0x2545F4914F6CDD1D
K2 = 0x5851F42D4C957F2D
C  = 0x1D8E4E27C47D124
q_i = ((i + 1) * C) mod M
H1 = K1 * sum(byte_i * (2*i + 1)) mod M
H2 = K2 * sum(byte_i XOR q_i) mod M
```

Both multipliers are odd and therefore invertible modulo `M`. Multiply the recorded lane differences by their modular inverses, then choose the signed 64-bit representative. The direction throughout this audit is **rank 2/6 minus the other group**. Let the resulting values be `DA` and `DB`.

These signed representatives are the exact unmultiplied integer differences, not merely one possible interpretation of a wrapped residue. For a chunk of `N = 65536` bytes:

```text
abs(DA) <= 255 * sum(2*i + 1) = 255*N^2 = 1,095,216,660,480
abs(DB) <= 255*N                        =        16,711,680
```

Both bounds are below `2^63`. For the second bound, XOR with an 8-bit byte can change only the low eight bits of `q_i`; the unchanged high bits cancel when subtracting the two observations at the same position. Modular reduction of the original sum does not invalidate this difference bound.

## What the modulo-eight agreement means

All 30 changed chunks satisfy `DA == DB (mod 8)`. This is **not universal**, but it is also **not specific to FP32 least-significant bytes**.

Because `C == 4 (mod 8)`, `q_i` is zero or four modulo eight. XOR with four is addition of four modulo eight; thus for every old/new byte pair at a fixed position:

```text
DB_i == new_i - old_i                  (mod 8)
DA_i - DB_i == 2*i*(new_i - old_i)      (mod 8)
```

After summing, the observed agreement holds exactly when:

```text
sum(i * (new_i - old_i)) == 0           (mod 4)
```

Changes restricted to positions divisible by four satisfy this condition, but many other histories do too. The full-array CPU controls include:

| Byte position | Old → new | DA | DB | Agreement modulo eight |
|---|---:|---:|---:|---|
| 1 | 0 → 1 | 3 | 1 | No: a counterexample to universality |
| 1 | 0 → 4 | 12 | 4 | Yes, despite changing byte offset 1 of FP32 |
| 2 | 0 → 2 | 10 | 2 | Yes, despite changing byte offset 2 of FP32 |

Changes at multiple positions can also cancel in this congruence. The reproduction exhaustively checks the identities for 64 mask phases and all 256×256 old/new byte pairs: **4,194,304 cases**. The low mask byte repeats after 64 positions because `C mod 256 = 36`. No probability or likelihood of a particular error mechanism follows without a justified distribution of byte changes.

## Exhaustive single-byte constraints

For exactly one changed byte, with change `d` at position `i`, the first lane requires `DA = d*(2*i+1)`. The tool enumerates every nonzero `d` from −255 through 255, retaining only valid odd multipliers and positions inside the chunk. It then enumerates all old bytes `v` from 0 through 255, requiring `v+d` to remain in range and:

```text
((v+d) XOR (q_i & 255)) - (v XOR (q_i & 255)) == DB
```

Every surviving candidate has a synthetic full-chunk witness verified using the complete two-lane hash formula. This establishes compatibility with the **difference constraints**; it does not reconstruct the absolute recorded fingerprint pair or prove that the unknown original chunk has the candidate old byte.

The nine proposed ±1 changes at the least-significant byte of an FP32 word all survive:

| Chunk | FP32 index within chunk | Byte delta | Number of compatible old bytes |
|---:|---:|---:|---:|
| 0 | 1000 | −1 | 32 |
| 3 | 11450 | +1 | 192 |
| 5 | 10918 | −1 | 192 |
| 7 | 5049 | −1 | 192 |
| 9 | 3643 | +1 | 32 |
| 12 | 14743 | +1 | 192 |
| 13 | 11652 | +1 | 192 |
| 19 | 12154 | +1 | 32 |
| 31 | 469 | −1 | 192 |

The complete set of single-byte explanations is broader. Each entry below is `(byte position within chunk, byte delta, compatible old-byte count)`:

| Chunk | All single-byte candidates |
|---:|---|
| 0 | (4000, −1, 32) |
| 3 | (45800, +1, 192) |
| 5 | (4852, −9, 16); (43672, −1, 192) |
| 6 | (37720, +2, 128) |
| 7 | (20196, −1, 192) |
| 9 | (14572, +1, 32) |
| 12 | (58972, +1, 192); (6552, +9, 30) |
| 13 | (46608, +1, 192) |
| 14 | (21394, +2, 128) |
| 16 | (16968, −2, 128) |
| 19 | (48616, +1, 32) |
| 22 | (13520, −2, 64) |
| 23 | (8068, +14, 32) |
| 24 | (1369, −8, 128) |
| 27 | (25554, +2, 128) |
| 31 | (208, −9, 24); (1876, −1, 192) |

Thus **16 of 30 chunks permit a one-byte explanation** under these constraints. Positions for chunks 14 and 27 are byte offset 2 within FP32; chunk 24 is byte offset 1. Even conditioning on a single changed byte does not force all observed differences into the least-significant byte.

Chunks **1, 2, 4, 8, 10, 11, 15, 18, 21, 25, 26, 28, 29, 30** have no one-byte explanation. Each therefore requires at least two changed bytes. The resulting lower bound is `16*1 + 14*2 = 44` bytes. Because these are 30 disjoint aligned chunks, at least 30 FP32 elements differ. These bounds are not claimed tight; two changed bytes could belong to one FP32 element. Equal fingerprints for chunks 17 and 20 do not prove those chunks are byte-identical.

## Exact collision and inference limits

Consider three equally spaced byte positions whose old values are `(2, 2, 2)` and new values are `(3, 0, 3)`. Their byte changes are `(+1, −2, +1)`. The first lane's linear weights cancel. The constant `C` is divisible by four, so each `q_i` has its low two bits clear; for byte values zero through three, the second lane's difference is just the byte difference. Its sum also cancels. Both hash lanes therefore remain exactly equal, before and after multiplication and modular reduction.

The reproduction repeats this construction over consecutive disjoint triples in a full 64-KiB chunk. It verifies **65,535 changed bytes and 16,384 changed FP32 words with identical two-lane fingerprints**. Every little-endian FP32 value in both arrays is finite. This is an algebraic limitation of the fingerprint, not evidence that the production tensor followed this constructed history.

Consequently, small observed lane differences cannot establish sparse changes or bound numerical error. Matching lanes cannot rule out dense differences. The nine ±1 candidates are useful conditional possibilities, not recovered corruption locations. Combining the observations with actual tensor dumps would permit stronger conclusions; those bytes were not captured for this original prepare-time refusal. This audit does not identify the historical writer, decide which replica is correct, or propose a numerical fix.

## Reproduction

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python \
  isoexec/debug/tools/refusal_investigation/fingerprint_sparsity_audit.py \
  --decoded /mnt/local_store/refusal-work-20260919/step13-provenance-decoded.json \
  --out /mnt/local_store/refusal-work-20260919/step13-investigation/fingerprint-sparsity-audit.json
```

Result: 30 changed chunks, 16 single-byte-compatible chunks, 44 minimum changed bytes. All exhaustive identities, full-array candidate witnesses, negative controls, and finite dense-collision checks passed. Ruff passed for the reproduction tool. Generated results remain outside the workspace.
